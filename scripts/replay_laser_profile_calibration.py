"""Replay archived calibration profiles with frozen board poses and unchanged train/holdout roles."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id,utc_now
from scanner_app.laser_calibration import _fit_plane
from scanner_app.reconstruction import intersect_camera_rays
from laser_profile_refinement import DEFAULTS,refine_stripes
from diagnose_gauge_block_errors import checked,metrics
from reconstruct_gauge_block_trial import plane_fit
from gauge_block_trial_core import reference_points


def crossing_ray(stripes,K,dist):
    lines=[];support=[];scale=(K[0,0]+K[1,1])/2
    for points in stripes.values():
        if len(points)<30:return None
        u=cv2.undistortPoints(points[:,None,:],K,dist).reshape(-1,2)
        vx,vy,x,y=cv2.fitLine((u*scale).astype(np.float32),cv2.DIST_HUBER,0,.001,.001).ravel()
        direction=np.array([vx,vy]);origin=np.array([x,y])/scale
        lines.append((direction,origin));support.append((u-origin)@direction)
    (u,p),(v,q)=lines
    if abs(np.linalg.det(np.column_stack([u,-v])))<.1:return None
    t,s=np.linalg.solve(np.column_stack([u,-v]),q-p)
    if not (support[0].min()<=t<=support[0].max() and support[1].min()<=s<=support[1].max()):return None
    return np.r_[p+t*u,1.]


def depth_gap(ray,planes):
    depths=[float(-p[3]/(np.array(p[:3])@ray)) for p in planes.values()]
    return {'depths_mm':depths,'signed_z_gap_mm':depths[1]-depths[0]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached-profile-run',type=Path)
    parser.add_argument('--minimum-sigma',type=float)
    parser.add_argument('--allow-partial-training',action='store_true')
    args=parser.parse_args()
    config=dict(DEFAULTS)
    if args.minimum_sigma is not None:
        if not 1.05<=args.minimum_sigma<=1.5:raise ValueError('Only an explicitly recorded narrower-width diagnostic is supported')
        config['accepted_sigma_bounds_px']=[args.minimum_sigma,DEFAULTS['accepted_sigma_bounds_px'][1]]
    source=ROOT/'results/calibration/20261114_173326_15d65164_laser_solve'
    original_bytes=(source/'report.json').read_bytes();original=json.loads(original_bytes)
    audit=json.loads((source/'audit.json').read_text(encoding='utf-8'))
    rows=[r for r in original['stripe_checks'] if 'board_plane_camera' in r and 'error' not in r]
    archived=np.load(source/'laser_points.npz');labels=list(original['result'])
    old_planes={label:np.array(original['result'][label]['laser_plane']['coefficients']) for label in labels}
    intr_input=original['result'][labels[0]]['inputs']['intrinsics'];intr=json.loads(checked(intr_input['path'],intr_input['sha256']))
    K=np.array(intr['camera_matrix']);dist=np.array(intr['distortion'])
    frozen={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
    for item in audit['source_reports']:checked(item['path'],item['sha256'])
    for item in audit['all_raw_images']:checked(item['path'],item['sha256'])
    assert len(rows)==22 and sum(r['role']=='fit' for r in rows)==17 and sum(r['role']=='holdout' for r in rows)==5
    output=ROOT/'results/calibration'/(run_id()+'_profile_replay');output.mkdir(parents=True)
    protocol={'created_utc':utc_now(),'original_report':str(source/'report.json'),'original_sha256':hashlib.sha256(original_bytes).hexdigest(),
              'intrinsics':intr_input,'frozen_original_files':frozen,'config':config,
              'profile_implementation_sha256':hashlib.sha256((ROOT/'scripts/laser_profile_refinement.py').read_bytes()).hexdigest(),
              'train_frames':17,'holdout_frames':5,'board_pose_policy':'Use archived board_plane_camera exactly; no new corner/PnP fit.',
              'proposal_policy':'Archived original pixel proposals; Gaussian fit with the explicitly recorded config. Gauge defaults unless minimum-sigma override is recorded.',
              'fit_policy':'Same frame-balanced robust plane solver; fit frames only; old-center matched-subset selection control.',
              'minimum_per_frame':'30 accepted image profiles spanning 80 pixels; failed coverage prevents publishing a candidate model.',
              'gauge_policy':'Separate downstream consistency check only; no gauge points, nominal dimensions or layer corrections used in plane fitting.'}
    protocol['allow_partial_training']=args.allow_partial_training
    if args.allow_partial_training:protocol['minimum_per_frame']='Frames below 30 accepted profiles or 80px span are logged and excluded from candidate training; original roles unchanged; all held-out frame coverage reported.'
    cached=None;cached_quality=None
    if args.cached_profile_run:
        cache=args.cached_profile_run;cp=json.loads((cache/'protocol.json').read_text(encoding='utf-8'))
        assert cp['original_sha256']==protocol['original_sha256'] and cp['profile_implementation_sha256']==protocol['profile_implementation_sha256']
        assert cp['config']==DEFAULTS
        cached=np.load(cache/'profile_points.npz')
        with (cache/'profile_quality.csv').open(encoding='utf-8',newline='') as stream:cached_quality=list(csv.DictReader(stream))
        protocol['cached_fit_inputs']={str(cache/name):hashlib.sha256((cache/name).read_bytes()).hexdigest() for name in ('protocol.json','profile_quality.csv','profile_points.npz')}
        protocol['cache_policy']='Fit parameters and fitted pixels reused exactly; only explicit image-width acceptance gate may be reclassified. No geometric residual used.'
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');print(output,flush=True)
    frames=[];qualities=[];arrays={};coverage_failures=[]
    for i,row in enumerate(rows):
        gray=cv2.imdecode(np.frombuffer(checked(row['image_path'],row['image_sha256']),np.uint8),0)
        seeds={label:archived[f'frame_{i:02d}_{label}_pixels'] for label in labels}
        if cached is None:refined=refine_stripes(gray,seeds,config)
        else:
            refined={}
            for label in labels:
                qr=[]
                for c in cached_quality:
                    if int(c['frame'])!=i or c['laser']!=label:continue
                    q={k:float(v) for k,v in c.items() if k not in ('frame','role','laser','old_point_index','accepted','reasons')}
                    reasons=[v for v in c['reasons'].split('|') if v and v!='width_outside_range']
                    if not config['accepted_sigma_bounds_px'][0]<=q['sigma_px']<=config['accepted_sigma_bounds_px'][1]:reasons.append('width_outside_range')
                    q.update(accepted=not reasons,reasons=reasons);qr.append(q)
                refined[label]={'pixels':cached[f'frame_{i:02d}_{label}_new_pixels'],'profiles':qr,'accepted':np.array([q['accepted'] for q in qr])}
                assert len(qr)==len(seeds[label])
        entry={'index':i,'role':row['role'],'image':row['image_path'],'sha256':row['image_sha256'],
                                                      'board_plane':np.array(row['board_plane_camera']),'lasers':{}}
        for label in labels:
            old_xyz=archived[f'frame_{i:02d}_{label}_xyz_mm'];recomputed=intersect_camera_rays(seeds[label],K,dist,entry['board_plane'])
            assert np.allclose(old_xyz,recomputed,atol=1e-9,rtol=0)
            new=refined[label];keep=new['accepted'];new_xyz=intersect_camera_rays(new['pixels'],K,dist,entry['board_plane'])
            span=float(np.linalg.norm(np.ptp(new['pixels'][keep],axis=0))) if keep.any() else 0
            if keep.sum()<30 or span<80:coverage_failures.append({'frame':i,'laser':label,'count':int(keep.sum()),'span_px':span})
            entry['lasers'][label]={'old_all':old_xyz,'old_matched':old_xyz[keep],'new_all':new_xyz,'new_matched':new_xyz[keep],
                                     'pixels':new['pixels'],'keep':keep,'old_pixels':seeds[label]}
            for k,quality in enumerate(new['profiles']):qualities.append(dict(quality,frame=i,role=row['role'],laser=label,old_point_index=k))
            for name,value in [('old_pixels',seeds[label]),('new_pixels',new['pixels']),('accepted',keep),('new_board_xyz_mm',new_xyz)]:arrays[f'frame_{i:02d}_{label}_{name}']=value
        frames.append(entry)
        print(f'Frame {i+1}/22 {row["role"]}: '+str({label:int(entry['lasers'][label]['keep'].sum()) for label in labels}),flush=True)
    np.savez_compressed(output/'profile_points.npz',**arrays)
    with (output/'profile_quality.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(qualities[0]));writer.writeheader()
        for q in qualities:writer.writerow(dict(q,reasons='|'.join(q['reasons'])))
    report={'status':'replay_complete','coverage_failures':coverage_failures,'verified_raw_count':len(audit['all_raw_images']),
            'quality_reasons':dict(Counter(reason for q in qualities for reason in q['reasons'])),'lasers':{},'frames':[]}
    candidate={};selection={}
    for label in labels:
        train=[f for f in frames if f['role']=='fit'];held=[f for f in frames if f['role']=='holdout']
        reproduced,_=_fit_plane([f['lasers'][label]['old_all'] for f in train],10)
        assert np.allclose(reproduced,old_planes[label],rtol=0,atol=1e-9)
        rec={'old_coefficients':old_planes[label].tolist(),'roles':{},'old_solver_reproduced_max_coefficient_difference':float(np.max(abs(reproduced-old_planes[label])))}
        bad={f['frame'] for f in coverage_failures if f['laser']==label}
        usable_train=[f for f in train if f['index'] not in bad]
        rec['excluded_fit_frames_due_to_image_coverage']=[f['index'] for f in train if f['index'] in bad]
        rec['insufficient_holdout_coverage_frames']=[f['index'] for f in held if f['index'] in bad]
        if (not bad or args.allow_partial_training) and len(usable_train)>=3:
            selection[label],_=_fit_plane([f['lasers'][label]['old_matched'] for f in usable_train],10)
            candidate[label],spread=_fit_plane([f['lasers'][label]['new_matched'] for f in usable_train],10)
            rec.update(candidate_coefficients=candidate[label].tolist(),selection_control_coefficients=selection[label].tolist(),training_spread_mm=spread,
                       actual_candidate_fit_frame_count=len(usable_train),
                       normal_change_deg=float(np.degrees(np.arccos(np.clip(old_planes[label][:3]@candidate[label][:3],-1,1)))))
            payload={'status':'offline_candidate_not_activated','laser_id':label,'coordinate_frame':'OpenCV camera frame','units':'mm',
                     'coefficients':candidate[label].tolist(),'fit_frame_ids':[f['sha256'] for f in usable_train],'holdout_frame_ids':[f['sha256'] for f in held],
                     'intrinsics':intr_input,'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()}
            (output/f'candidate_{label}.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
        for role in ('fit','holdout'):
            fs=[f for f in frames if f['role']==role];summary={'frame_count':len(fs)}
            for point_set in ('old_all','old_matched','new_all','new_matched'):
                pts=np.concatenate([f['lasers'][label][point_set] for f in fs]);summary[point_set+'_old_plane_mm']=metrics(pts@old_planes[label][:3]+old_planes[label][3])
            summary['retained_fraction']=summary['new_matched_old_plane_mm']['count']/summary['old_all_old_plane_mm']['count']
            if label in candidate:
                pts=np.concatenate([f['lasers'][label]['new_matched'] for f in fs]);summary['new_matched_candidate_plane_mm']=metrics(pts@candidate[label][:3]+candidate[label][3])
                pts=np.concatenate([f['lasers'][label]['old_matched'] for f in fs]);summary['old_matched_selection_control_plane_mm']=metrics(pts@selection[label][:3]+selection[label][3])
                for model_name,model in [('old',old_planes[label]),('candidate',candidate[label])]:
                    errors=[]
                    for f in fs:
                        z=intersect_camera_rays(f['lasers'][label]['pixels'][f['lasers'][label]['keep']],K,dist,model)
                        errors.extend(z@f['board_plane'][:3]+f['board_plane'][3])
                    summary[model_name+'_model_board_normal_mm_on_new_matched']=metrics(errors)
            rec['roles'][role]=summary
        report['lasers'][label]=rec
    crossing=[]
    for f in frames:
        row={'frame':f['index'],'role':f['role'],'image':f['image'],'lasers':{}}
        for label in labels:
            obs=f['lasers'][label];p=obs['new_matched'];row['lasers'][label]={'original_count':len(obs['old_all']),'retained_count':len(p),
                'old_plane_mm':metrics(p@old_planes[label][:3]+old_planes[label][3]) if len(p) else {'count':0,'error':'No profiles passed the unchanged quality gates'}}
            if label in candidate:row['lasers'][label]['candidate_plane_mm']=metrics(p@candidate[label][:3]+candidate[label][3])
        ray=crossing_ray({label:f['lasers'][label]['pixels'][f['lasers'][label]['keep']] for label in labels},K,dist)
        row['supported_crossing']=ray is not None
        if ray is not None:
            c={'frame':f['index'],'role':f['role'],'ray':ray.tolist(),'old':depth_gap(ray,old_planes)}
            if len(candidate)==2:c['candidate']=depth_gap(ray,candidate)
            crossing.append(c)
        report['frames'].append(row)
    report['calibration_crossings']=crossing
    report['crossing_summary']={role:{model:metrics([c[model]['signed_z_gap_mm'] for c in crossing if c['role']==role]) for model in (['old','candidate'] if len(candidate)==2 else ['old'])} for role in ('fit','holdout') if any(c['role']==role for c in crossing)}
    if len(candidate)==2:
        # No gauge-based fitting: only forward evaluation of separately derived candidate planes.
        gauge=ROOT/'results/reconstruction/20261114_182003_7ae2c090_profile_refined_gauge'
        gp=json.loads((gauge/'protocol.json').read_text(encoding='utf-8'));gplan=json.loads(checked(gp['plan']['path'],gp['plan']['sha256']))
        for item in gp['inputs'].values():checked(item['path'],item['sha256'])
        gr=json.loads(checked(gp['baseline'],gp['baseline_sha256']));a=np.load(gauge/'points.npz');new_xyz=np.zeros_like(a['xyz_reference_mm'])
        for i in np.unique(a['station_id']):
            angle=np.deg2rad(gr['frames'][i]['encoder_predicted_angle_deg'])
            for j,label in enumerate(labels):
                mask=(a['station_id']==i)&(a['laser_id']==j);cam=intersect_camera_rays(a['pixels'][mask],K,dist,candidate[label])
                new_xyz[mask]=reference_points(cam,np.array(gplan['axis']),np.array(gplan['axis_point_mm']),angle)
        original_board=np.load(ROOT/'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz')
        blank=~original_board['text_mask'][a['original_point_id']];g_center,_,g_fit=plane_fit(a['xyz_reference_mm']);gn=np.array(g_fit['normal'])
        gauge_results={}
        for name,xyz in [('old_models',a['xyz_reference_mm']),('candidate_models',new_xyz)]:
            fits=[plane_fit(xyz[blank&(a['laser_id']==j)])[2] for j in (0,1)]
            height=[-(np.array(f['normal'])@g_center+f['offset'])/(np.array(f['normal'])@gn) for f in fits]
            gauge_results[name]={'same_old_common_plane_mm':metrics((xyz-g_center)@gn),'own_plane':plane_fit(xyz)[2],
                                 'outside_text_channel_separation_mm':float(abs(height[1]-height[0])),
                                 'outside_text_channel_angle_deg':float(np.degrees(np.arccos(np.clip(abs(np.dot(fits[0]['normal'],fits[1]['normal'])),-1,1)))) }
        gc=json.loads((ROOT/'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json').read_text())
        ray_checks=[]
        for c in gc['same_image_crossing_depth_checks']:
            if not c['inside_both_measured_line_spans']:continue
            ray=np.r_[c['normalized_intersection'],1.];ray_checks.append({'station':c['station'],'old':depth_gap(ray,old_planes),'candidate':depth_gap(ray,candidate)})
        gauge_results['same_rays_crossing_summary']={name:metrics([r[name]['signed_z_gap_mm'] for r in ray_checks]) for name in ('old','candidate')}
        gauge_results['same_rays_crossings']=ray_checks;gauge_results['fit_usage']='None: gauge images/points/40mm never used for fitting or parameter selection.'
        report['gauge_check']=gauge_results
        np.savez_compressed(output/'gauge_candidate_evaluation_only.npz',xyz_reference_mm=new_xyz,original_point_id=a['original_point_id'])
    for path,digest in frozen.items():checked(path,digest)
    checked(intr_input['path'],intr_input['sha256'])
    report['preservation']='All pre-existing original calibration directory files and camera intrinsics verified unchanged. No active configurations edited.'
    report['limitations']='Archived held-out board poses are fixed but not independent metrology. Plane incidence, board-normal distances, and camera-Z gaps are distinct metrics. New centers retain the original proposal support. No hardware use.'
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'coverage_failures':coverage_failures,'heldout':{k:v['roles']['holdout'] for k,v in report['lasers'].items()},'crossings':report['crossing_summary'],'gauge':report.get('gauge_check',{})}),flush=True)


if __name__=='__main__':main()
