"""Offline pose sensitivity; fixed stripe pixels, fixed role IDs, no active calibration edits."""
import hashlib,json
from pathlib import Path
import cv2,numpy as np
from scanner_app.core import ROOT,run_id,detect_board,utc_now
from scanner_app.laser_calibration import _fit_plane
from scanner_app.reconstruction import intersect_camera_rays
from solve_turntable_calibration import laser_free_corners
from diagnose_gauge_block_errors import checked,metrics
from replay_laser_profile_calibration import depth_gap


def main():
    previous=ROOT/'results/calibration/20261114_183104_fbbfa177_profile_replay'
    protocol=json.loads((previous/'protocol.json').read_text());replay=json.loads((previous/'report.json').read_text())
    original=json.loads(checked(protocol['original_report'],protocol['original_sha256']));intr=json.loads(checked(protocol['intrinsics']['path'],protocol['intrinsics']['sha256']))
    for path,digest in protocol['frozen_original_files'].items():checked(path,digest)
    arrays=np.load(previous/'profile_points.npz');K=np.array(intr['camera_matrix']);dist=np.array(intr['distortion']);labels=list(original['result'])
    gx=np.tile(np.arange(11),8);gy=np.repeat(np.arange(8),11);obj=np.column_stack([gx,gy,np.zeros(88)]).astype(float)*10
    variants=['original_12px','interleaved_even','interleaved_odd','exclude_24px','left_half','right_half','top_half','bottom_half']
    output=ROOT/'results/calibration'/(run_id()+'_pose_sensitivity');output.mkdir(parents=True);print(output,flush=True)
    (output/'protocol.json').write_text(json.dumps({'created_utc':utc_now(),'replay_source':str(previous),'replay_sha256':hashlib.sha256((previous/'report.json').read_bytes()).hexdigest(),
          'variants':variants,'fixed_inputs':'Accepted stripe pixels, camera intrinsics, fit/holdout IDs and the 17/15 candidate training-frame selection.',
          'limits':'Spatial halves have weaker conditioning. Diagnostic family, not model selection. No variant selected by gauge residual.'},indent=2),encoding='utf-8')
    frames=[];corners_saved={}
    for i,row in enumerate(original['stripe_checks']):
        im=cv2.imdecode(np.frombuffer(checked(row['image_path'],row['image_sha256']),np.uint8),0);board=detect_board(im,11,8)
        if not board['found']:raise ValueError('Archived checkerboard no longer detected')
        corners=np.array(board['corners'],float);corners_saved[f'frame_{i:02d}']=corners
        keep=np.ones(88,bool);keep[row['pose_corners_excluded']]=False
        old_stripes={label:arrays[f'frame_{i:02d}_{label}_old_pixels'] for label in labels}
        masks={'original_12px':keep,'interleaved_even':keep&((gx+gy)%2==0),'interleaved_odd':keep&((gx+gy)%2==1),
               'exclude_24px':laser_free_corners(corners,old_stripes,24),
               'left_half':keep&(gx<5),'right_half':keep&(gx>5),'top_half':keep&(gy<4),'bottom_half':keep&(gy>=4)}
        f={'index':i,'role':row['role'],'image':row['image_path'],'poses':{}}
        meta=json.loads(Path(row['image_path']).with_suffix('.json').read_text());f['utc']=meta['trigger_sent_utc']
        for name in variants:
            m=masks[name]
            if m.sum()<24:raise ValueError('Insufficient spatial-subset corners')
            ok,rv,tv=cv2.solvePnP(obj[m],corners[m],K,dist)
            if not ok:raise ValueError('Subset pose failed')
            rot=cv2.Rodrigues(rv)[0];normal=rot[:,2];plane=np.r_[normal,-normal@tv.ravel()]
            projected=cv2.projectPoints(obj,rv,tv,K,dist)[0].reshape(-1,2);errors=np.linalg.norm(projected-corners,axis=1)
            f['poses'][name]={'plane':plane.tolist(),'rvec':rv.ravel().tolist(),'tvec':tv.ravel().tolist(),'used_corners':int(m.sum()),
                              'fit_corner_px':metrics(errors[m]),'other_original_safe_corners_px':metrics(errors[keep&(~m)]) if (keep&(~m)).any() else None}
        ref=np.array(f['poses']['original_12px']['plane']);arch=np.array(row['board_plane_camera'])
        assert np.allclose(ref,arch,atol=1e-8,rtol=0)
        R=cv2.Rodrigues(np.array(f['poses']['original_12px']['rvec']))[0];c=obj.mean(0)@R.T+np.array(f['poses']['original_12px']['tvec']);ray=c/c[2]
        for name,v in f['poses'].items():
            p=np.array(v['plane']);v['center_ray_z_shift_mm']=float(-p[3]/(p[:3]@ray)-c[2]);v['normal_difference_deg']=float(np.degrees(np.arccos(np.clip(p[:3]@ref[:3],-1,1))))
        frames.append(f);print(f'Pose subsets {i+1}/22',flush=True)
    np.savez_compressed(output/'corners.npz',**corners_saved)
    gauge=json.loads((ROOT/'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json').read_text())
    gauge_rays=[np.r_[c['normalized_intersection'],1.] for c in gauge['same_image_crossing_depth_checks'] if c['inside_both_measured_line_spans']]
    results={}
    for name in variants:
        models={};per_laser={}
        for label in labels:
            excluded=set(replay['lasers'][label]['excluded_fit_frames_due_to_image_coverage']);training=[]
            for f in frames:
                i=f['index']
                if f['role']!='fit' or i in excluded:continue
                pix=arrays[f'frame_{i:02d}_{label}_new_pixels'][arrays[f'frame_{i:02d}_{label}_accepted']]
                training.append(intersect_camera_rays(pix,K,dist,np.array(f['poses'][name]['plane'])))
            model,spread=_fit_plane(training,10);models[label]=model
            if name=='original_12px':assert np.allclose(model,replay['lasers'][label]['candidate_coefficients'],atol=1e-8,rtol=0)
            # The evaluation board geometry is locked to the archived original pose, not changed with the variant.
            residuals=[]
            for f in frames:
                if f['role']!='holdout':continue
                i=f['index'];pix=arrays[f'frame_{i:02d}_{label}_new_pixels'][arrays[f'frame_{i:02d}_{label}_accepted']]
                xyz=intersect_camera_rays(pix,K,dist,np.array(f['poses']['original_12px']['plane']));residuals.extend(xyz@model[:3]+model[3])
            per_laser[label]={'coefficients':model.tolist(),'train_frames':len(training),'transverse_spread_mm':spread,'fixed_pose_holdout_incidence_mm':metrics(residuals)}
        shifts=[f['poses'][name]['center_ray_z_shift_mm'] for f in frames]
        corner=[f['poses'][name]['other_original_safe_corners_px'] for f in frames if f['poses'][name]['other_original_safe_corners_px'] is not None]
        result={'lasers':per_laser,'board_center_depth_shift_mm':metrics(shifts),
                'gauge_same_rays_gap_mm':metrics([depth_gap(ray,models)['signed_z_gap_mm'] for ray in gauge_rays]),
                'corner_validation_rms_px':float(np.sqrt(sum(x['rms']**2*x['count'] for x in corner)/sum(x['count'] for x in corner))) if corner else None}
        results[name]=result
    for path,digest in protocol['frozen_original_files'].items():checked(path,digest)
    report={'status':'offline_pose_sensitivity_complete','variants':results,'frames':frames,
            'limits':'No external 3D truth. Different corner subsets can expose sensitivity but cannot uniquely distinguish board warp, print error, lens-model residual and noisy corner localization. Spatial-half results are not replacement calibrations.',
            'preservation':'All original calibration files verified unchanged.'}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:{'gauge_gap_mean_mm':v['gauge_same_rays_gap_mm']['mean'],'gauge_gap_rms_mm':v['gauge_same_rays_gap_mm']['rms'],'pose_depth_rms_mm':v['board_center_depth_shift_mm']['rms'],'corner_validation_rms_px':v['corner_validation_rms_px'],'heldout_rms_mm':{label:d['fixed_pose_holdout_incidence_mm']['rms'] for label,d in v['lasers'].items()}} for k,v in results.items()}),flush=True)


if __name__=='__main__':main()
