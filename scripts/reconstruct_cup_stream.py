"""Offline partial cup cloud with fixed calibration and measured exposure timing."""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
from capture_cup_continuous_trial import frozen_inputs
from cup_time_alignment import sync_data
from cup_stripe_extraction import extract_curved_stripes,ROI,PROFILE,LABELS
from gauge_block_trial_core import reference_points
from scanner_app.reconstruction import _indexed_ray_intersections
from scanner_app.core import ROOT,run_id,utc_now


def write_ply(path,xyz,laser):
    colors=np.array([[235,85,55],[35,180,160]],np.uint8)[laser]
    with path.open('x',encoding='ascii',newline='\n') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment units mm; frozen calibration; partial cup; experimental exposure timing\n')
        stream.write('comment OpenCV camera frame at batch starting orientation; red positive-slope laser, teal negative\n')
        stream.write(f'element vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(stream,np.c_[xyz,colors],fmt=['%.9f']*3+['%d']*3)
    lines=path.read_text(encoding='ascii').splitlines();start=lines.index('end_header')+1
    values=np.array([[float(v) for v in line.split()[:3]] for line in lines[start:]])
    if values.shape!=xyz.shape or not np.allclose(values,xyz,rtol=0,atol=1e-8):raise ValueError('PLY readback failed')


def preview(path,xyz,lid,axis,center,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    e1=np.array([1.,0,0]);e1-=axis*np.dot(e1,axis);e1/=np.linalg.norm(e1)
    up=-axis;e2=np.cross(up,e1)
    q=(xyz-center)@np.array([e1,e2,up]).T
    colors=np.array([[235,85,55],[35,180,160]])[lid]/255
    fig=plt.figure(figsize=(12,4.8))
    ax=fig.add_subplot(131,projection='3d');ax.scatter(*q.T,c=colors,s=.6,alpha=.7,linewidths=0)
    ax.view_init(elev=15,azim=-65);ax.set_box_aspect(np.maximum(np.ptp(q,axis=0),1));ax.set_xlabel('X (mm)');ax.set_ylabel('Depth (mm)');ax.set_zlabel('Height (mm)')
    for n,pair,name in [(132,(0,2),'Front projection'),(133,(0,1),'Top projection')]:
        ax=fig.add_subplot(n);ax.scatter(q[:,pair[0]],q[:,pair[1]],c=colors,s=.5,linewidths=0)
        ax.set_aspect('equal');ax.set_title(name);ax.set_xlabel('X (mm)');ax.set_ylabel('Height (mm)' if pair[1]==2 else 'Depth (mm)');ax.grid(alpha=.2)
    fig.suptitle(title+'\nRed / teal: two lasers. No surface fitting, smoothing, or hole filling.')
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture',type=Path);parser.add_argument('--label',required=True)
    args=parser.parse_args()
    if args.label not in ('cup_5s','cup_10s'):parser.error('Known batch label required')
    inputs=frozen_inputs();source=json.loads(args.capture.read_text(encoding='utf-8'))
    if source['inputs']!=inputs or source['inputs_after']!=inputs:raise ValueError('Capture calibration mismatch')
    if source['motion']['status']!='motor_motion_and_stop_verified':raise ValueError('Unverified motion')
    frames,ft,et,counts,timing=sync_data(source)
    intr=json.loads(Path(inputs['intrinsics']['path']).read_text());K=np.array(intr['camera_matrix']);dist=np.array(intr['distortion'])
    lasers=json.loads(Path(inputs['laser']['path']).read_text(encoding='utf-8'))['result']
    planes={k:np.array(lasers[k]['laser_plane']['coefficients']) for k in LABELS}
    axis_data=json.loads(Path(inputs['axis']['path']).read_text());axis=np.array(axis_data['axis_camera']);center=np.array(axis_data['point_camera_mm'])
    scale=axis_data['encoder_angle_model']['radians_per_count']
    clock_path=ROOT/'results/scans/20261114_190116_846182a5_cup_time_alignment/report.json'
    clock_payload=clock_path.read_bytes();shift=json.loads(clock_payload)['estimated_encoder_time_query_shift_s']
    output=ROOT/'results/reconstruction'/(run_id()+'_'+args.label);output.mkdir(parents=True)
    protocol={'created_utc':utc_now(),'capture':{'path':str(args.capture.resolve()),'sha256':hashlib.sha256(args.capture.read_bytes()).hexdigest()},
        'inputs':inputs,'clock_model':{'path':str(clock_path),'sha256':hashlib.sha256(clock_payload).hexdigest(),'query_shift_s':shift},
        'image_roi_xyxy':ROI,'profile_config':PROFILE,'image_sampling_step_px':6,
        'selection':'image profile quality, unambiguous branch, positive finite depth; no 3D model/outlier fitting',
        'angles':'ExposureStart + exposure/2, camera latch QPC mapping, fixed clock shift, narrow motor encoder interpolation',
        'coordinate_frame':'OpenCV camera at this batch starting orientation; mm',
        'scope':'visible laser-illuminated curved band only; no full-cup/full-circle or metrology claim'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(output,flush=True)
    moving=source['motion']['motion_samples'];valid_start=moving[0]['host_read_end_ns']/1e9;valid_end=moving[-1]['host_read_start_ns']/1e9
    chosen_before=False;chosen_after=False;rows=[];all_xyz=[];all_uv=[];all_lid=[];all_fid=[];all_good=[];all_angles=[];reason_counts=Counter()
    quality_rows=[];verified=0
    for i,frame in enumerate(frames):
        path=Path(frame['image']);payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=frame['image_sha256']:raise ValueError('Raw image changed')
        verified+=1;phase=frame['capture_phase'];row={'frame_index':i,'frame_number':frame['frame_number'],'image':str(path),'capture_phase':phase}
        if phase=='before':
            if chosen_before:row.update(status='excluded',reason='redundant stopped repeat');rows.append(row);continue
            chosen_before=True;count=0.;row['angle_assignment']='first stationary encoder baseline; capture before drive preparation'
        elif phase=='after_verified_stop':
            if chosen_after:row.update(status='excluded',reason='redundant stopped repeat');rows.append(row);continue
            chosen_after=True;count=float(np.median(counts[-3:]));row['angle_assignment']='verified stopped final encoder median'
        else:
            stamp=ft[i]+shift;right=int(np.searchsorted(et,stamp))
            if (not valid_start<=stamp<=valid_end or right==0 or right>=len(et) or et[right]-et[right-1]>.2):
                row.update(status='excluded',reason='exposure outside dense monitored motion interval; no startup/stop extrapolation');rows.append(row);continue
            count=float(np.interp(stamp,et,counts));row['angle_assignment']='exposure midpoint to encoder interpolation';row['encoder_bracket_s']=float(et[right]-et[right-1])
        angle=count*scale;row['encoder_predicted_angle_deg']=float(np.degrees(angle))
        gray=cv2.imdecode(np.frombuffer(payload,np.uint8),0)
        try:result=extract_curved_stripes(gray)
        except ValueError as exc:row.update(status='extraction_failed',error=str(exc));rows.append(row);continue
        kept=0;candidates=0
        for laser,label in enumerate(LABELS):
            item=result[label];uv=item['pixels'];xyz,indices=_indexed_ray_intersections(uv,K,dist,planes[label])
            good=item['accepted'][indices];q=reference_points(xyz,axis,center,angle)
            all_xyz.append(q);all_uv.append(uv[indices]);all_lid.extend([laser]*len(q));all_fid.extend([i]*len(q));all_good.extend(good.tolist());all_angles.extend([angle]*len(q))
            kept+=int(good.sum());candidates+=len(q)
            for index in indices:
                profile=item['profiles'][index];reason_counts.update(profile['reasons'])
                quality_rows.append({'frame_index':i,'laser':laser,'pixel':uv[index].tolist(),**profile})
        row.update(status='reconstructed',candidate_points=candidates,accepted_points=kept);rows.append(row)
        if i in (0,len(frames)//2,len(frames)-3):
            overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            for label,item in result.items():
                for uv,good in zip(item['pixels'],item['accepted']):
                    cv2.circle(overlay,tuple(np.rint(uv).astype(int)),3,(0,255,0) if good else (0,0,255),1)
            cv2.imwrite(str(output/f'extraction_frame_{i:03d}.jpg'),overlay[750:1300,1000:1820])
        if i%10==0:print(f'{args.label}: {i+1}/{len(frames)} frames; current accepted {kept}',flush=True)
    if not all_xyz:raise ValueError('No reconstructible frames')
    xyz=np.concatenate(all_xyz);uv=np.concatenate(all_uv);lid=np.asarray(all_lid);fid=np.asarray(all_fid);good=np.asarray(all_good,bool);angles=np.asarray(all_angles)
    np.savez_compressed(output/'all_candidates.npz',xyz_reference_mm=xyz,pixels=uv,laser_id=lid,frame_index=fid,accepted=good,angle_rad=angles)
    np.savez_compressed(output/'points.npz',xyz_reference_mm=xyz[good],pixels=uv[good],laser_id=lid[good],frame_index=fid[good],angle_rad=angles[good])
    write_ply(output/(args.label+'.ply'),xyz[good],lid[good])
    for k,label in enumerate(LABELS):
        mask=good&(lid==k);write_ply(output/(label+'.ply'),xyz[mask],lid[mask])
    preview(output/'preview.png',xyz[good],lid[good],axis,center,f'{args.label}: {good.sum():,} measured points; partial band')
    if frozen_inputs()!=inputs:raise ValueError('Frozen calibration changed during reconstruction')
    report={'status':'partial_cup_preview_reconstructed','protocol':protocol,'output_directory':str(output),
        'ply':str(output/(args.label+'.ply')),'raw_images_verified':verified,'frames':rows,
        'candidate_points':len(xyz),'accepted_points':int(good.sum()),'per_laser_points':{label:int((good&(lid==k)).sum()) for k,label in enumerate(LABELS)},
        'rejection_reasons':dict(reason_counts),'calibration_hashes_unchanged':True,'ply_coordinates_readback_verified':True,
        'angle_range_deg':np.degrees([angles.min(),angles.max()]).tolist(),'bbox_camera_reference_mm':[xyz[good].min(0).tolist(),xyz[good].max(0).tolist()],
        'timing_audit':timing,'limitations':['Partial illuminated cup band, not entire cup or 360 degrees.',
        'Original two-plane mismatch is not corrected; red and teal identify the original laser planes.',
        'Ten-second optical timing validation had insufficient long-baseline image correspondences; preview only.',
        'No surface smoothing, shape fitting, ICP, scale correction, or hole filling.']}
    (output/'profile_quality.json').write_text(json.dumps(quality_rows),encoding='utf-8')
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('ply','accepted_points','angle_range_deg','rejection_reasons')}),flush=True)


if __name__=='__main__':main()
