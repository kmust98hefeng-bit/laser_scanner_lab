"""Offline fixed-calibration reconstruction with image-profile fitting and fair subset comparisons."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from laser_profile_refinement import DEFAULTS,refine_stripes
from gauge_block_trial_core import extract_object_stripes,reconstruct_stripes,reference_points
from diagnose_gauge_block_errors import checked,metrics
from reconstruct_gauge_block_trial import plane_fit
from scanner_app.core import ROOT,run_id,utc_now


def write_ply(path,xyz,lid):
    colors=np.array([[235,65,45],[40,185,90]],np.uint8)[lid]
    with path.open('w',encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\ncomment units mm; original camera reference; frozen calibration\nelement vertex '+str(len(xyz))+'\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p,c in zip(xyz,colors):f.write(' '.join([*(f'{v:.10f}' for v in p),*(str(v) for v in c)])+'\n')


def pooled(rows,key):
    return float(np.sqrt(sum(v[key]['count']*v[key]['rms']**2 for v in rows)/sum(v[key]['count'] for v in rows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('baseline',type=Path);args=parser.parse_args()
    raw=args.baseline.read_bytes();r=json.loads(raw);cap=json.loads(checked(r['capture']['path'],r['capture']['sha256']))
    plan=json.loads(checked(r['plan']['path'],r['plan']['sha256']))
    for item in plan['inputs'].values():checked(item['path'],item['sha256'])
    source_npz=args.baseline.parent/'points.npz';old=np.load(source_npz)
    n=np.array(r['overall_plane_diagnostic']['normal']);d=r['overall_plane_diagnostic']['offset'];original=old['xyz_reference_mm'];old_res=original@n+d
    output=ROOT/'results/reconstruction'/(run_id()+'_profile_refined_gauge');output.mkdir(parents=True)
    # Freeze before processing any new-method images; no post-result threshold search.
    protocol={'created_utc':utc_now(),'baseline':str(args.baseline.resolve()),'baseline_sha256':hashlib.sha256(raw).hexdigest(),
              'baseline_npz_sha256':hashlib.sha256(source_npz.read_bytes()).hexdigest(),'plan':r['plan'],'inputs':plan['inputs'],
              'profile_config':DEFAULTS,'implementation_sha256':hashlib.sha256((ROOT/'scripts/laser_profile_refinement.py').read_bytes()).hexdigest(),
              'development_station_indices':list(range(12)),'evaluation_station_indices':list(range(12,17)),
              'evaluation_limit':'Existing images and baseline errors were previously inspected. This is a predeclared subset for this fixed method, not a new blind independent dataset.',
              'selection_rule':'Image-only profile quality. No point-to-plane or known-length selection; no whole-line projection.',
              'comparison_rule':'Unchanged baseline fitted plane, all candidates and exact same retained original-point IDs.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');print(output,flush=True)
    points=[];refined_pixels=[];accepted=[];profiles=[];repeat=[];image_checks=[];frame_failures=[]
    for i,s in enumerate(cap['stations']):
        angle=s['observed_motor_counts']*plan['encoder_radians_per_count'];frames=cap['groups'][s['name']];base_frames=[];new_frames=[]
        for k,f in enumerate(frames):
            image_bytes=checked(f['image'],f['image_sha256']);im=cv2.imdecode(np.frombuffer(image_bytes,np.uint8),0)
            image_checks.append(f)
            try:
                strips=extract_object_stripes(im,np.array(s['roi_polygon_px']));refined=refine_stripes(im,strips,DEFAULTS)
                base_frames.append(strips);new_frames.append(refined)
            except ValueError as error:
                frame_failures.append({'station':i,'frame':k,'error':str(error)});base_frames.append(None);new_frames.append(None)
                if k==0:raise
        count=0
        for j,label in enumerate(plan['laser_planes']):
            current=new_frames[0][label];p=base_frames[0][label];take=(old['station_id']==i)&(old['laser_id']==j)
            if not np.allclose(p,old['pixels'][take],atol=1e-10):raise ValueError('Baseline frontend changed')
            xyz=reconstruct_stripes({label:current['pixels']},plan)[label]
            q=reference_points(xyz,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
            points.append(q);refined_pixels.append(current['pixels']);accepted.extend(current['accepted']);count+=int(current['accepted'].sum())
            ids=np.flatnonzero(take)
            for idx,row in zip(ids,current['profiles']):profiles.append(dict(row,original_point_id=int(idx),station=i,laser=j))
            center=p.mean(0);_,_,v=np.linalg.svd(p-center,full_matrices=False);direction=v[0];u=(p-center)@direction
            for k in (1,2):
                if base_frames[k] is None:continue
                pp=base_frames[k][label];npix=new_frames[k][label]['pixels'];good=new_frames[k][label]['accepted']
                t=(pp-center)@direction;order=np.argsort(t);t=t[order];pp=pp[order];npix=npix[order];good=good[order]
                ins=np.searchsorted(t,u);valid=(ins>0)&(ins<len(t))&current['accepted'];ins=np.clip(ins,1,len(t)-1)
                valid&=(t[ins]-t[ins-1]<3.1)&good[ins]&good[ins-1]
                if not valid.any():
                    frame_failures.append({'station':i,'frame':k,'laser':j,'error':'No common quality-accepted repeat positions'});continue
                row={'station':i,'laser':j,'repeat':k,'count':int(valid.sum())}
                for name,second,first in [('baseline',pp,original[take]),('refined',npix,q)]:
                    interp=np.column_stack([np.interp(u[valid],t,second[:,axis]) for axis in (0,1)])
                    z=reconstruct_stripes({label:interp},plan)[label];aligned=reference_points(z,np.array(plan['axis']),np.array(plan['axis_point_mm']),angle)
                    row[name+'_normal_mm']=metrics((aligned-first[valid])@n)
                repeat.append(row)
        print(f'Processed station {i+1}/{len(cap["stations"])}; image-quality accepted {count}',flush=True)
    xyz=np.concatenate(points);pixel=np.concatenate(refined_pixels);keep=np.array(accepted,dtype=bool);sid=old['station_id'];lid=old['laser_id']
    assert len(xyz)==len(original)==len(profiles)
    res=xyz@n+d
    def comparison(mask):
        retained=mask&keep
        return {'candidate_count':int(mask.sum()),'retained_count':int(retained.sum()),'retained_fraction':float(retained.sum()/mask.sum()),
                'baseline_all_common_plane_mm':metrics(old_res[mask]),'refined_all_common_plane_mm':metrics(res[mask]),
                'baseline_same_retained_common_plane_mm':metrics(old_res[retained]),'refined_retained_common_plane_mm':metrics(res[retained])}
    report={'status':'offline_profile_comparison_complete','protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest(),
            'overall':comparison(np.ones(len(xyz),bool)),'development_subset':comparison(sid<12),'evaluation_subset':comparison(sid>=12),
            'per_station':{str(i):comparison(sid==i) for i in np.unique(sid)},'per_laser':{str(j):comparison(lid==j) for j in np.unique(lid)},
            'quality_rejection_reasons':dict(Counter(reason for p in profiles for reason in p['reasons'])),
            'same_pose_repeats':repeat,'baseline_repeat_rms_on_same_retained_positions_mm':pooled(repeat,'baseline_normal_mm'),
            'refined_repeat_rms_on_same_retained_positions_mm':pooled(repeat,'refined_normal_mm'),
            'retained_own_plane_diagnostic':plane_fit(xyz[keep])[2],
            'verified_raw_images':image_checks,'frame_failures':frame_failures,'output_directory':str(output),
            'limitations':['Descriptive flat-patch consistency, not length or absolute XYZ accuracy.',
                          'Profile rejection leaves holes; no interpolation or manufactured surface.',
                          'Existing straight cross-stripe proposals remain specific to this planar object patch.',
                          'Same historical data, not independent hardware validation. No hardware commands issued.']}
    np.savez_compressed(output/'all_candidates.npz',xyz_reference_mm=xyz,pixels=pixel,station_id=sid,laser_id=lid,accepted=keep,original_point_id=np.arange(len(xyz)))
    np.savez_compressed(output/'points.npz',xyz_reference_mm=xyz[keep],pixels=pixel[keep],station_id=sid[keep],laser_id=lid[keep],original_point_id=np.flatnonzero(keep))
    write_ply(output/'front_face_refined.ply',xyz[keep],lid[keep]);write_ply(output/'all_fitted_candidates.ply',xyz,lid)
    with (output/'profile_quality.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(profiles[0]));writer.writeheader()
        for row in profiles:writer.writerow(dict(row,reasons='|'.join(row['reasons'])))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    center,basis,_=plane_fit(original);uv=(original-center)@basis[:2].T
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),sharex=True,sharey=True)
    for ax,mask,values,title in [(axes[0],np.ones(len(xyz),bool),old_res,'Original'),(axes[1],np.ones(len(xyz),bool),res,'Gaussian fit: all candidates'),(axes[2],keep,res,'Gaussian fit: image quality accepted')]:
        s=ax.scatter(uv[mask,0],uv[mask,1],c=values[mask],cmap='coolwarm',vmin=-1,vmax=1,s=4)
        ax.set_title(f'{title}\n{mask.sum()} points; RMS {np.sqrt(np.mean(values[mask]**2)):.3f} mm');ax.set_aspect('equal');ax.set_xlabel('Original footprint U (mm)')
    axes[0].set_ylabel('Original footprint V (mm)');fig.colorbar(s,ax=axes.ravel().tolist(),label='Deviation from unchanged baseline plane (mm)',shrink=.7)
    fig.suptitle('Frozen calibration; matched original point IDs; rejected points remain in audit files')
    fig.savefig(output/'comparison_preview.png',dpi=160);plt.close(fig)
    # Verify serialized cloud and frozen inputs before reporting success.
    lines=(output/'front_face_refined.ply').read_text().splitlines();start=lines.index('end_header')+1
    readback=np.array([[float(x) for x in line.split()[:3]] for line in lines[start:]])
    assert readback.shape==xyz[keep].shape and np.allclose(readback,xyz[keep],rtol=0,atol=1e-9)
    for item in plan['inputs'].values():checked(item['path'],item['sha256'])
    assert hashlib.sha256(args.baseline.read_bytes()).hexdigest()==protocol['baseline_sha256']
    report['verification']='Refined PLY coordinates read back; source report and frozen calibration hashes unchanged.'
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['overall','evaluation_subset','baseline_repeat_rms_on_same_retained_positions_mm','refined_repeat_rms_on_same_retained_positions_mm','quality_rejection_reasons','frame_failures']}),flush=True)


if __name__=='__main__':main()
