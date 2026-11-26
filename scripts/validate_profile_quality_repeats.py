"""Archived three-frame static repeats: paired center repeatability and uncertainty."""
import hashlib,json
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id
from capture_cup_continuous_trial import frozen_inputs
from laser_profile_refinement import refine_stripes
from laser_profile_quality import refine_quality,local_frames,propagate_center_uncertainty
from replay_profile_quality import GAUGE,LABELS,read,save
from diagnose_cup_gauge_consistency import stats
from reconstruct_gauge_block_trial import plane_fit


def main():
    inputs=frozen_inputs();gp=read(GAUGE/'protocol.json');gr=read(gp['baseline']);capture=read(gr['capture']['path']);a=np.load(GAUGE/'all_candidates.npz')
    intr=read(inputs['intrinsics']['path']);K=np.array(intr['camera_matrix']);D=np.array(intr['distortion']);raw=read(inputs['laser']['path'])['result']
    planes={k:np.array(raw[k]['laser_plane']['coefficients']) for k in LABELS};axis=np.array(read(inputs['axis']['path'])['axis_camera'])
    oldgood=np.load(GAUGE/'points.npz');_,basis,_=plane_fit(oldgood['xyz_reference_mm']);reference_normal=basis[-1]
    text=np.load(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')['text_mask']
    out=ROOT/'results/reconstruction'/(run_id()+'_quality_static_repeats');out.mkdir();print(out,flush=True)
    protocol={'inputs':inputs,'stations':'All 17 existing accepted gauge stations, all three raw repeats; fixed v1 candidate positions in all repeats.',
              'selection':'Identical points accepted by both algorithms in all three frames; no geometric residual selection.',
              'uncertainty':'Center proxy is conditional, assessed against within-burst dispersion; shared bias is not observable in repeats.'};save(out/'protocol.json',protocol)
    records=[];pool={m:{k:[] for k in ('center_px','normal_mm','standardized_random','standardized_proxy')} for m in ('v1','v2')};verified=0
    for i,f in enumerate(gr['frames']):
        masks={k:(a['station_id']==i)&(a['laser_id']==j) for j,k in enumerate(LABELS)};seeds={k:a['pixels'][m] for k,m in masks.items()};runs=[]
        for entry in capture['groups'][f['station']]:
            path=Path(entry['image']);payload=path.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=entry['image_sha256']:raise ValueError('Raw changed')
            verified+=1;im=cv2.imdecode(np.frombuffer(payload,np.uint8),0);runs.append({'v1':refine_stripes(im,seeds),'v2':refine_quality(im,seeds)})
        row={'station':i,'images':capture['groups'][f['station']],'lasers':{}}
        angle=np.deg2rad(f['encoder_predicted_angle_deg']);R=cv2.Rodrigues(axis*angle)[0]
        for k in LABELS:
            common=np.logical_and.reduce([r[m][k]['accepted'] for r in runs for m in ('v1','v2')]);blank=~text[masks[k]];use=common&blank
            tangent,n=local_frames(seeds[k]);rec={'common_all':int(common.sum()),'common_blank':int(use.sum()),'methods':{}}
            for method in ('v1','v2'):
                uv=np.array([r[method][k]['pixels'] for r in runs]);delta=np.einsum('ijk,jk->ij',uv-uv.mean(0),n)
                xyz=[];u_random=[];u_proxy=[]
                for r in runs:
                    item=r[method][k]
                    rand=np.array([q['center_standard_error_px'] if method=='v1' else q['u_center_random_px'] for q in item['profiles']])
                    proxy=rand if method=='v1' else np.array([q['u_center_proxy_px'] for q in item['profiles']])
                    prop=propagate_center_uncertainty(item['pixels'],n,proxy,K,D,planes[k]);xyz.append(prop['xyz_camera_mm']@R)
                    u_random.append(rand);u_proxy.append(proxy)
                xyz=np.array(xyz);height=(xyz-xyz.mean(0))@reference_normal
                # Residuals from a 3-frame mean have variance (1-1/3)*u^2 when independent and equal-noise.
                zr=delta/np.maximum(np.array(u_random)*np.sqrt(2/3),1e-6);zp=delta/np.maximum(np.array(u_proxy)*np.sqrt(2/3),1e-6)
                values={'center_px':delta[:,use].ravel(),'normal_mm':height[:,use].ravel(),'standardized_random':zr[:,use].ravel(),'standardized_proxy':zp[:,use].ravel()}
                rec['methods'][method]={name:stats(v) for name,v in values.items()}
                for name,v in values.items():pool[method][name].extend(v.tolist())
            row['lasers'][k]=rec
        records.append(row);save(out/'progress.json',{'stations_done':i+1,'records':records});print(f'Repeat station {i+1}/17',flush=True)
    assert inputs==frozen_inputs()
    summary={m:{k:stats(v) for k,v in d.items()} for m,d in pool.items()}
    for m,d in pool.items():summary[m]['proxy_two_sigma_coverage']=float(np.mean(abs(np.array(d['standardized_proxy']))<=2))
    report={'status':'archived_repeat_validation_complete','protocol':protocol,'summary':summary,'records':records,'raw_images_verified':verified,'calibration_hashes_unchanged':True,
            'limits':['Within-burst repeatability is not absolute accuracy. Three frames give weak per-point variance estimates.',
                      'Nearby points and repeats are correlated; pooled sample count is not independent degrees of freedom.',
                      'Uncertainty proxy excludes shared material/laser/calibration bias; cannot use coverage here to certify total XYZ uncertainty.']}
    save(out/'report.json',report);print(json.dumps({'output':str(out),'summary':summary}),flush=True)


if __name__=='__main__':main()
