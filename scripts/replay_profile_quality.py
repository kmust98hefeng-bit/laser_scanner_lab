"""Replay image-quality v2 on archived boards, gauge and cup with frozen geometry."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT,run_id,utc_now
from scanner_app.reconstruction import intersect_camera_rays
from laser_profile_quality import CONFIG,refine_quality,propagate_center_uncertainty
from replay_laser_profile_calibration import crossing_ray,depth_gap
from diagnose_cup_gauge_consistency import crossing,SOURCES,stats,surface_overlap
from reconstruct_gauge_block_trial import plane_fit
from gauge_block_trial_core import reference_points
from reconstruct_cup_stream import write_ply,preview

LABELS=('image_slope_positive','image_slope_negative')
REPLAY=ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay'
GAUGE=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def comparison_masks(old,new):return {'v1_accepted':old,'v1_common':old&new,'v2_common':old&new,'v2_accepted':new}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--domains',nargs='+',choices=['checkerboard','gauge','cup'],default=['checkerboard','gauge','cup']);args=parser.parse_args()
    inputs=frozen_inputs();intr=read(inputs['intrinsics']['path']);K=np.array(intr['camera_matrix']);D=np.array(intr['distortion'])
    original=read(inputs['laser']['path']);planes={k:np.array(original['result'][k]['laser_plane']['coefficients']) for k in LABELS}
    ad=read(inputs['axis']['path']);axis=np.array(ad['axis_camera']);axiscenter=np.array(ad['point_camera_mm'])
    out=ROOT/'results/reconstruction'/(run_id()+'_profile_quality_v2');out.mkdir();print(out,flush=True)
    frozen={};raw_verified=set();records=[];qualities=[];arrays={};domain_results={};failures=[]
    def freeze(p):frozen[str(p)]=digest(p)
    for v in inputs.values():freeze(v['path'])
    freeze(ROOT/'scripts/laser_profile_quality.py')
    protocol={'created_utc':utc_now(),'inputs':inputs,'config':CONFIG,'domains':args.domains,'algorithm_sha256':digest(ROOT/'scripts/laser_profile_quality.py'),
              'proposal_policy':'Use archived v1 fitted candidate centers as image-only starting positions, including v1 rejected candidates; unchanged candidate identity.',
              'evaluation':'All output masks and weights use image diagnostics only, no plane/shape/dimension residual; report full and identical-support comparisons.',
              'uncertainty':'Conditional rank-one XYZ covariance from profile-normal center random uncertainty and model-sensitivity proxy. Camera/plane/pose/encoder errors and physical reflectance center bias not included.',
              'integration':'Offline quality frontend; old frontend and active calibration remain unchanged. Hard-invalid points omitted, warnings downweight fusion suggestion.',
              'validation_status':'Previously inspected archival data, not blind acceptance. New stationary board/exposure sweep pending operator placement.'}
    save(out/'protocol.json',protocol)
    sources=[]
    if 'checkerboard' in args.domains:
        for name in ('profile_points.npz','protocol.json','report.json'):freeze(REPLAY/name)
        a=np.load(REPLAY/'profile_points.npz')
        frames=[]
        for i,f in enumerate(original['stripe_checks']):
            frames.append({'frame':i,'image':f['image_path'],'sha256':f['image_sha256'],'role':f['role'],'board_plane':f['board_plane_camera'],
                           'pixels':{k:a[f'frame_{i:02d}_{k}_new_pixels'] for k in LABELS},'accepted':{k:a[f'frame_{i:02d}_{k}_accepted'] for k in LABELS},'angle':0.})
        sources.append(('checkerboard',frames))
    if 'gauge' in args.domains:
        for name in ('all_candidates.npz','protocol.json','report.json'):freeze(GAUGE/name)
        a=np.load(GAUGE/'all_candidates.npz');gp=read(GAUGE/'protocol.json');gr=read(gp['baseline']);freeze(gp['baseline'])
        if digest(gp['baseline'])!=gp['baseline_sha256']:raise ValueError('Gauge baseline changed')
        frames=[]
        for i,f in enumerate(gr['frames']):
            frames.append({'frame':i,'image':f['image'],'sha256':f['image_sha256'],'role':'evaluation','angle':float(np.deg2rad(f['encoder_predicted_angle_deg'])),
                           'pixels':{k:a['pixels'][(a['station_id']==i)&(a['laser_id']==j)] for j,k in enumerate(LABELS)},
                           'accepted':{k:a['accepted'][(a['station_id']==i)&(a['laser_id']==j)] for j,k in enumerate(LABELS)}})
        sources.append(('gauge',frames))
    if 'cup' in args.domains:
        for batch,folder in SOURCES.items():
            for name in ('all_candidates.npz','report.json','protocol.json'):freeze(folder/name)
            a=np.load(folder/'all_candidates.npz');rep=read(folder/'report.json');source=read(rep['protocol']['capture']['path']);cr=read(source['camera_report']);hashes={v['image']:v['image_sha256'] for v in cr['frames']}
            frames=[]
            for f in rep['frames']:
                if f['status']!='reconstructed':continue
                i=f['frame_index'];frames.append({'frame':i,'image':f['image'],'sha256':hashes[f['image']],'role':'evaluation','angle':float(np.deg2rad(f['encoder_predicted_angle_deg'])),
                    'pixels':{k:a['pixels'][(a['frame_index']==i)&(a['laser_id']==j)] for j,k in enumerate(LABELS)},
                    'accepted':{k:a['accepted'][(a['frame_index']==i)&(a['laser_id']==j)] for j,k in enumerate(LABELS)}})
            sources.append((batch,frames))
    for domain,frames in sources:
        parts={k:[] for k in ('xyz_v1','xyz_v2','pixels_v1','pixels_v2','accepted_v1','accepted_v2','laser_id','frame_index','quality_weight','u_center_random_px','u_center_model_sensitivity_px','u_center_proxy_px','u_xyz_random_mm','u_xyz_proxy_mm','dxyz_dcenter_reference_mm_per_px','covariance_reference_conditional_mm2')}
        for fi,f in enumerate(frames):
            payload=Path(f['image']).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=f['sha256']:raise ValueError('Raw image changed')
            raw_verified.add(f['image']);gray=cv2.imdecode(np.frombuffer(payload,np.uint8),0)
            try:new=refine_quality(gray,f['pixels'])
            except Exception as exc:
                failures.append({'domain':domain,'frame':f['frame'],'error':repr(exc)});raise
            row={'domain':domain,'frame':f['frame'],'role':f['role'],'image':f['image'],'sha256':f['sha256'],'lasers':{},'crossings':{}}
            variants={name:{} for name in ('v1_accepted','v1_common','v2_common','v2_accepted')}
            for j,k in enumerate(LABELS):
                oldpix=f['pixels'][k];item=new[k];newpix=item['pixels'];oldkeep=f['accepted'][k];newkeep=item['accepted'];n=len(oldpix)
                p=propagate_center_uncertainty(newpix,item['normals'],np.array([q['u_center_proxy_px'] for q in item['profiles']]),K,D,planes[k])
                xyz1=intersect_camera_rays(oldpix,K,D,planes[k]);xyz2=p['xyz_camera_mm'];R=cv2.Rodrigues(axis*f['angle'])[0];derivative=p['dxyz_dcenter_mm_per_px']@R
                u_random=np.array([q['u_center_random_px'] for q in item['profiles']]);u_proxy=np.array([q['u_center_proxy_px'] for q in item['profiles']])
                cov=derivative[:,:,None]*derivative[:,None,:]*u_proxy[:,None,None]**2
                for name,value in [('xyz_v1',reference_points(xyz1,axis,axiscenter,f['angle'])),('xyz_v2',reference_points(xyz2,axis,axiscenter,f['angle'])),
                    ('pixels_v1',oldpix),('pixels_v2',newpix),('accepted_v1',oldkeep),('accepted_v2',newkeep),('laser_id',np.full(n,j)),('frame_index',np.full(n,f['frame'])),
                    ('quality_weight',np.array([q['quality_weight'] for q in item['profiles']])),('u_center_random_px',u_random),('u_center_model_sensitivity_px',np.array([q['u_center_model_sensitivity_px'] for q in item['profiles']])),
                    ('u_center_proxy_px',u_proxy),('u_xyz_random_mm',np.linalg.norm(derivative,axis=1)*u_random),('u_xyz_proxy_mm',p['u_xyz_norm_conditional_mm']),
                    ('dxyz_dcenter_reference_mm_per_px',derivative),('covariance_reference_conditional_mm2',cov)]:parts[name].append(value)
                summaries={}
                for name,m in comparison_masks(oldkeep,newkeep).items():
                    pix=oldpix if name.startswith('v1') else newpix;variants[name][k]=pix[m]
                    if 'board_plane' in f:
                        bp=np.array(f['board_plane']);xyz=xyz1 if name.startswith('v1') else xyz2
                        summaries[name]=stats(xyz[m]@bp[:3]+bp[3])
                row['lasers'][k]={'candidates':n,'v1_accepted':int(oldkeep.sum()),'v2_accepted':int(newkeep.sum()),'common':int((oldkeep&newkeep).sum()),'board_normal_mm':summaries,
                                 'common_center_displacement_px':stats(np.linalg.norm(newpix-oldpix,axis=1)[oldkeep&newkeep]),'accepted_u_xyz_proxy_mm':stats(p['u_xyz_norm_conditional_mm'][newkeep])}
                for index,q in enumerate(item['profiles']):qualities.append(dict(q,domain=domain,frame=f['frame'],laser=j,index=index,pixel_v1=oldpix[index].tolist(),pixel_v2=newpix[index].tolist(),v1_accepted=bool(oldkeep[index]),
                                                                              u_xyz_random_mm=float(np.linalg.norm(derivative[index])*u_random[index]),u_xyz_proxy_mm=float(p['u_xyz_norm_conditional_mm'][index]),
                                                                              fusion_inverse_variance_weight_mm_minus2=float(p['inverse_variance_weight_mm_minus2'][index]*q['quality_weight'])))
            for name,stripes in variants.items():
                if domain.startswith('cup'):
                    c=crossing(list(stripes.values()),K,D);ray=None if c is None else np.array(c['ray'])
                else:ray=crossing_ray(stripes,K,D)
                row['crossings'][name]=None if ray is None else depth_gap(ray,planes)['signed_z_gap_mm']
            records.append(row)
            if fi%5==0:print(f'{domain}: {fi+1}/{len(frames)}',flush=True)
        a={k:np.concatenate(v) for k,v in parts.items()};arrays[domain]=a;np.savez_compressed(out/f'{domain}_quality_points.npz',**a)
        counts={'candidates':len(a['xyz_v1']),'v1_accepted':int(a['accepted_v1'].sum()),'v2_accepted':int(a['accepted_v2'].sum()),'common':int((a['accepted_v1']&a['accepted_v2']).sum())}
        summary={'counts':counts,'crossings':{}}
        for role in sorted({f['role'] for f in frames}):
            rr=[r for r in records if r['domain']==domain and r['role']==role];supported=[r for r in rr if r['crossings']['v1_common'] is not None and r['crossings']['v2_common'] is not None]
            summary['crossings'][role]={'common_supported_frames':[r['frame'] for r in supported],**{m:stats([r['crossings'][m] for r in supported]) for m in ('v1_common','v2_common')}}
        if domain=='checkerboard':
            summary['board_normal_comparison']={}
            for role in ('fit','holdout'):
                summary['board_normal_comparison'][role]={}
                for k in LABELS:
                    rr=[r['lasers'][k] for r in records if r['domain']==domain and r['role']==role]
                    summary['board_normal_comparison'][role][k]={m:{'n':sum(r['board_normal_mm'][m]['n'] for r in rr),'rms':float(np.sqrt(sum(r['board_normal_mm'][m].get('rms',0)**2*r['board_normal_mm'][m]['n'] for r in rr)/max(1,sum(r['board_normal_mm'][m]['n'] for r in rr))))} for m in ('v1_accepted','v1_common','v2_common','v2_accepted')}
        if domain=='gauge':
            oldref=a['xyz_v1'][a['accepted_v1']];c,b,fit=plane_fit(oldref);normal=b[-1]
            textpath=ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz';freeze(textpath);blank=~np.load(textpath)['text_mask']
            assert len(blank)==len(a['xyz_v1']);summary['surface_comparison']={}
            for name,m in comparison_masks(a['accepted_v1'],a['accepted_v2']).items():
                xyz=a['xyz_v1'] if name.startswith('v1') else a['xyz_v2'];valid=m&blank;fits=[plane_fit(xyz[valid&(a['laser_id']==j)])[2] for j in (0,1)]
                h=[-(np.array(f['normal'])@c+f['offset'])/(np.array(f['normal'])@normal) for f in fits];ripple=[]
                for station in np.unique(a['frame_index']):
                    for j in (0,1):
                        mask=valid&(a['frame_index']==station)&(a['laser_id']==j);q=xyz[mask]
                        if len(q)<4:continue
                        z=q-q.mean(0);_,_,b2=np.linalg.svd(z,full_matrices=False);t=z@b2[0];A=np.c_[np.ones(len(q)),t];height=(q-c)@normal;ripple.extend(height-A@np.linalg.lstsq(A,height,rcond=None)[0])
                summary['surface_comparison'][name]={'fixed_reference_plane_mm':stats((xyz[m]-c)@normal),'outside_text_channel_separation_mm':abs(float(h[1]-h[0])),
                                                   'outside_text_ripple_mm':stats(ripple),'own_fit':plane_fit(xyz[m])[2]}
        if domain!='checkerboard':
            good=a['accepted_v2'];write_ply(out/f'{domain}_quality_v2.ply',a['xyz_v2'][good],a['laser_id'][good])
            preview(out/f'{domain}_preview.png',a['xyz_v2'][good],a['laser_id'][good],axis,axiscenter,f'{domain} image-quality v2; fixed original calibration')
        domain_results[domain]=summary;save(out/'progress.json',{'completed_domains':domain_results,'frames_processed':len(records)})
    for domain in domain_results:
        qr=[q for q in qualities if q['domain']==domain];keep=[q for q in qr if q['accepted']]
        domain_results[domain]['quality']={'reject_reasons':dict(Counter(v for q in qr for v in q['reasons'])),'warning_reasons':dict(Counter(v for q in qr for v in q['warnings'])),
                                         'accepted_u_center_random_px':stats([q['u_center_random_px'] for q in keep]),'accepted_u_center_proxy_px':stats([q['u_center_proxy_px'] for q in keep]),
                                         'accepted_u_xyz_proxy_mm':stats([q['u_xyz_proxy_mm'] for q in keep])}
    save(out/'profile_quality.json',qualities)
    assert frozen_inputs()==inputs
    for p,h in frozen.items():assert digest(p)==h,p
    report={'status':'offline_replay_complete','protocol':protocol,'domains':domain_results,'frames':records,'failures':failures,'raw_images_verified':len(raw_verified),
            'source_hashes_unchanged':frozen,'calibration_hashes_unchanged':True,'new_live_board_validation':'pending_operator_placement',
            'limits':['Board PnP planes are not independently certified flatness; printing can affect stripe center.',
                      'Uncertainty excludes calibration, board pose, rotary/time errors and shared physical center biases; not a total metrology uncertainty.',
                      'Selection and regression use images only. Common-support controls distinguish center changes from rejected points.',
                      'No present-data tuning of thresholds to reduce 3D residuals; no smoothing, ICP or candidate plane activation.']}
    save(out/'report.json',report)
    from export_guarded_profile_quality import export_guarded
    export_guarded(out/'report.json')
    print(json.dumps({'output':str(out),'results':domain_results}),flush=True)


if __name__=='__main__':main()
