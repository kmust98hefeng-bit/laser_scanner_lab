"""One exploratory offline centroid-window comparison; no calibration or source edits."""
import hashlib,inspect,json
from pathlib import Path
import cv2,numpy as np
import solve_turntable_calibration as frontend
from gauge_block_trial_core import reconstruct_stripes,reference_points
from scanner_app.core import ROOT,run_id
from diagnose_gauge_block_errors import checked,metrics
from reconstruct_gauge_block_trial import plane_fit


def main():
    base=ROOT/'results/reconstruction/20261114_181106_c0e4864d_gauge_block_trial'
    r=json.loads((base/'report.json').read_text(encoding='utf-8'))
    cap=json.loads(checked(r['capture']['path'],r['capture']['sha256']));plan=json.loads(checked(r['plan']['path'],r['plan']['sha256']))
    for item in plan['inputs'].values():checked(item['path'],item['sha256'])
    old=np.load(base/'points.npz');n=np.array(r['overall_plane_diagnostic']['normal']);d=r['overall_plane_diagnostic']['offset']
    source=inspect.getsource(frontend.cross_stripes)
    token='neighborhood = peaks[valid, None] + np.arange(-2, 3)'
    assert source.count(token)==1
    changed=source.replace(token,'neighborhood = peaks[valid, None] + np.arange(-6, 7)')
    namespace=dict(frontend.__dict__);exec(changed,namespace);wide=namespace['cross_stripes']
    output=ROOT/'results/reconstruction'/(run_id()+'_stripe_window_comparison');output.mkdir(parents=True)
    (output/'diagnostic_frontend.py').write_text(changed,encoding='utf-8')
    clouds=[];repeat=[];rows=[]
    for i,s in enumerate(cap['stations']):
        frames=cap['groups'][s['name']];angle=s['observed_motor_counts']*plan['encoder_radians_per_count'];stripes=[]
        for f in frames:
            im=cv2.imdecode(np.frombuffer(checked(f['image'],f['image_sha256']),np.uint8),0)
            stripes.append(wide(im,np.array(s['roi_polygon_px']),background_kernel=21))
        for j,label in enumerate(plan['laser_planes']):
            p=stripes[0][label];xyz=reconstruct_stripes({label:p},plan)[label]
            q=reference_points(xyz,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
            take=(old['station_id']==i)&(old['laser_id']==j);assert len(q)==take.sum();clouds.append(q)
            rows.append({'station':i,'laser':j,'common_plane_mm':metrics(q@n+d),'pixel_shift_from_baseline':metrics(np.linalg.norm(p-old['pixels'][take],axis=1))})
            pc=p.mean(0);_,_,v=np.linalg.svd(p-pc,full_matrices=False);direction=v[0];normal=v[1];u=(p-pc)@direction
            for k,ss in enumerate(stripes[1:]):
                pp=ss[label];ut=(pp-pc)@direction;order=np.argsort(ut);ut=ut[order];pp=pp[order]
                ins=np.searchsorted(ut,u);valid=(ins>0)&(ins<len(ut));ins=np.clip(ins,1,len(ut)-1);valid&=(ut[ins]-ut[ins-1]<3.1)
                interp=np.column_stack([np.interp(u[valid],ut,pp[:,axis]) for axis in (0,1)])
                z=reconstruct_stripes({label:interp},plan)[label];aligned=reference_points(z,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
                repeat.append({'station':i,'laser':j,'repeat_index':k+1,'pixel_normal_shift':metrics((interp-p[valid])@normal),'plane_normal_shift_mm':metrics((aligned-q[valid])@n)})
    xyz=np.concatenate(clouds);assert len(xyz)==len(old['xyz_reference_mm'])
    result={'purpose':'Exploratory same-data A/B; thirteen versus five samples around the peak. Not independent validation or a certified corrected scan.',
            'baseline_report':str(base/'report.json'),'baseline_sha256':hashlib.sha256((base/'report.json').read_bytes()).hexdigest(),
            'changed_code_sha256':hashlib.sha256(changed.encode()).hexdigest(),'point_count_unchanged':len(xyz),
            'baseline_common_plane_mm':metrics(xyz@n+d),'own_plane_diagnostic':plane_fit(xyz)[2],
            'station_laser':rows,'same_pose_repeats':repeat}
    for key in ('pixel_normal_shift','plane_normal_shift_mm'):
        result['repeat_pooled_'+key]=float(np.sqrt(sum(v[key]['rms']**2*v[key]['count'] for v in repeat)/sum(v[key]['count'] for v in repeat)))
    diag=np.load(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')
    for label,mask in [('text',diag['text_mask']),('outside_text',~diag['text_mask'])]:result[label+'_baseline_common_plane_mm']=metrics((xyz@n+d)[mask])
    np.savez_compressed(output/'diagnostic_points_only.npz',xyz_reference_mm=xyz,station_id=old['station_id'],laser_id=old['laser_id'])
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(output);print(json.dumps({k:v for k,v in result.items() if k not in ('station_laser','same_pose_repeats')}))


if __name__=='__main__':main()
