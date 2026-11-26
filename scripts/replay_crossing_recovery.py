"""Replay frozen cup images with measured adaptive/2D crossing recovery only."""
import argparse,hashlib,json
import shutil
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from threadpoolctl import threadpool_limits
from scanner_app.core import ROOT,run_id,utc_now
from capture_cup_continuous_trial import frozen_inputs
from cup_stripe_extraction import extract_curved_stripes,LABELS,ROI
from crossing_stripe_refinement import recover_crossing,closure_diagnostic,CONFIG
from diagnose_cup_gauge_consistency import SOURCES,stats,crossing
from laser_profile_quality import propagate_center_uncertainty
from gauge_block_trial_core import reference_points
from reconstruct_cup_stream import write_ply,preview


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
    def encode(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,default=encode,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--max-frames',type=int)
    parser.add_argument('--amplitude-model',choices=['linear','knots'],default='linear');args=parser.parse_args()
    inputs=frozen_inputs();intr=read(inputs['intrinsics']['path']);K=np.array(intr['camera_matrix']);D=np.array(intr['distortion'])
    lp=read(inputs['laser']['path'])['result'];planes=[np.array(lp[k]['laser_plane']['coefficients']) for k in LABELS]
    ax=read(inputs['axis']['path']);axis=np.array(ax['axis_camera']);center=np.array(ax['point_camera_mm'])
    out=ROOT/'results/reconstruction'/(run_id()+'_crossing_recovery');out.mkdir();print(out,flush=True)
    hashes={};raw_count=0;batch_results={};allframes=[];failures=[]
    for name in ['crossing_stripe_refinement.py','cup_stripe_extraction.py','replay_crossing_recovery.py']:
        p=ROOT/'scripts'/name;hashes[str(p)]=sha(p)
        shutil.copyfile(p,out/('source_'+name))
    protocol={'created_utc':utc_now(),'inputs':inputs,'config':CONFIG,'proposal_scope':'Only columns excluded by original <32px inter-branch vertical spacing; all old accepted points unchanged.',
              'method':'Native-pixel 2D sum of two local curved Gaussian ridges with independent amplitude/width, amplitude gradients and linear background; even-parity pixel fitting, odd-parity image residual check; independent local fit per column.',
              'acceptance':'Image-only amplitude/SNR/saturation/angle/separated-arm support/covariance/window sensitivity. Never 3D error selection.',
              'constraint':'Image-only measured intersection checked against projected intersection of FIXED laser planes; hard/soft variants DIAGNOSTIC ONLY, never used to make the PLY.',
              'roles':'Algorithm/config fixed by synthetic checks before archived replay. All batches previously inspected; not blind/absolute metrology validation.',
              'scope':'Cup 5s and 10s only; original timing/axis and original extraction preserved. Partial band, not 360 degrees.',
              'max_frames':args.max_frames,'amplitude_model':args.amplitude_model,
              'radiometric_variant':'knots variant uses six free log-amplitude controls per branch, fixed seven knot positions; never a geometric/XYZ interpolation. No image acceptance thresholds relaxed.',
              'sources_at_start':hashes.copy()}
    save(out/'protocol.json',protocol)
    for batch,folder in SOURCES.items():
        for name in ['report.json','all_candidates.npz',batch+'.ply']:
            p=folder/name;hashes[str(p)]=sha(p)
        rep=read(folder/'report.json');a=np.load(folder/'all_candidates.npz');source=read(rep['protocol']['capture']['path']);camera=read(source['camera_report'])
        expected={v['image']:v['image_sha256'] for v in camera['frames']}
        frames=[f for f in rep['frames'] if f['status']=='reconstructed']
        if args.max_frames:frames=frames[:args.max_frames]
        added=[];records=[]
        for number,f in enumerate(frames):
            path=Path(f['image']);payload=path.read_bytes()
            if hashlib.sha256(payload).hexdigest()!=expected[str(path)]:raise ValueError('Raw image changed: '+str(path))
            raw_count+=1;gray=cv2.imdecode(np.frombuffer(payload,np.uint8),0);i=f['frame_index'];angle=np.deg2rad(f['encoder_predicted_angle_deg'])
            row={'batch':batch,'frame_index':i,'image':str(path),'image_sha256':expected[str(path)],'angle_rad':angle}
            try:
                baseline=extract_curved_stripes(gray);recovery=recover_crossing(gray,baseline,amplitude_model=args.amplitude_model)
                row.update(recovery)
                for point in recovery['candidates']:
                    j=point['laser'];pixel=np.array(point['pixel']);normal=np.array(point['normal']);u=point['u_center_proxy_px']
                    entry={'pixel':pixel,'laser_id':j,'frame_index':i,'accepted':bool(point['accepted']),'method':point['method'],
                           'xyz_reference_mm':[np.nan]*3,'u_xyz_conditional_mm':np.nan,'covariance_reference_conditional_mm2':np.full((3,3),np.nan)}
                    if point['accepted']:
                        prop=propagate_center_uncertainty(pixel[None],normal[None],np.array([u]),K,D,planes[j]);xyz=prop['xyz_camera_mm']
                        if not np.isfinite(xyz).all() or xyz[0,2]<=0:
                            point['accepted']=False;point['reasons'].append('invalid_ray_depth');entry['accepted']=False
                        else:
                            entry['xyz_reference_mm']=reference_points(xyz,axis,center,angle)[0]
                            R=cv2.Rodrigues(axis*angle)[0];entry['covariance_reference_conditional_mm2']=R.T@prop['covariance_xyz_conditional_mm2'][0]@R
                            entry['u_xyz_conditional_mm']=prop['u_xyz_norm_conditional_mm'][0]
                    added.append(entry)
                crossing_result=recovery.get('crossing')
                if crossing_result and crossing_result['intersection']:
                    observed=crossing_result['intersection']
                    row['closure']=closure_diagnostic(observed['pixel'],observed['covariance_pixel_conditional'],K,D,planes)
                    old=crossing([baseline[k]['pixels'][baseline[k]['accepted']] for k in LABELS],K,D)
                    if old:
                        ray=np.array(old['ray']);z=[-p[3]/(p[:3]@ray) for p in planes]
                        row['baseline_interpolated_crossing_gap_mm']=float(z[1]-z[0])
                row['status']='analyzed'
                if number in (0,len(frames)//2,len(frames)-1):
                    image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                    for k in LABELS:
                        for pixel in baseline[k]['pixels'][baseline[k]['accepted']]:cv2.circle(image,tuple(np.rint(pixel).astype(int)),2,(210,130,20),-1)
                    for p in recovery['candidates']:cv2.circle(image,tuple(np.rint(p['pixel']).astype(int)),2,(30,240,30) if p['accepted'] else (30,30,240),-1)
                    if crossing_result and crossing_result['intersection']:
                        px=crossing_result['intersection']['pixel'];cv2.drawMarker(image,tuple(np.rint(px).astype(int)),(0,255,255),cv2.MARKER_CROSS,13,1)
                    cv2.imwrite(str(out/f'{batch}_frame_{i:03d}.png'),image[ROI[1]:ROI[3],ROI[0]:ROI[2]])
            except Exception as exc:
                row.update(status='failed',error=repr(exc));failures.append({'batch':batch,'frame':i,'error':repr(exc)})
            records.append(row);allframes.append(row)
            if (number+1)%10==0 or number==0:print(f'{batch}: {number+1}/{len(frames)}',flush=True)
            save(out/'progress.json',{'batch':batch,'frames_done':number+1,'failures':failures})
        arrays={key:np.asarray([v[key] for v in added]) for key in ['pixel','laser_id','frame_index','accepted','method','xyz_reference_mm','u_xyz_conditional_mm','covariance_reference_conditional_mm2']}
        np.savez_compressed(out/f'{batch}_added_candidates.npz',**arrays)
        valid=np.asarray(arrays['accepted'],bool);base=a['accepted']&np.isin(a['frame_index'],[f['frame_index'] for f in frames])
        original=a['xyz_reference_mm'][base];original_lid=a['laser_id'][base]
        new=np.asarray(arrays['xyz_reference_mm'])[valid];new_lid=arrays['laser_id'][valid]
        xyz=np.concatenate([original,new]);lid=np.r_[original_lid,new_lid]
        write_ply(out/f'{batch}_crossing_recovered.ply',xyz,lid)
        if len(new):write_ply(out/f'{batch}_added_only.ply',new,new_lid)
        preview(out/f'{batch}_preview.png',xyz,lid,axis,center,batch+': original points + image-measured crossing recovery')
        goodcross=[r for r in records if r.get('crossing') and r['crossing'].get('intersection') and r['crossing']['intersection']['image_accepted']]
        paired=[r for r in goodcross if 'baseline_interpolated_crossing_gap_mm' in r]
        points=[p for r in records for p in r.get('candidates',[])]
        batch_results[batch]={'frames':len(frames),'baseline_points':int(base.sum()),'additional_candidates':len(added),'added_points':int(valid.sum()),'combined_points':len(xyz),
            'by_method':{m:{'candidates':sum(p['method']==m for p in points),'accepted':sum(p['method']==m and p['accepted'] for p in points)} for m in ['adaptive_single','joint_2d']},
            'rejection_reasons':dict(Counter(reason for p in points for reason in p['reasons'])),
            'accepted_image_crossings':len(goodcross),'paired_crossing_frames':[r['frame_index'] for r in paired],
            'baseline_gap_same_supported_frames_mm':stats([r['baseline_interpolated_crossing_gap_mm'] for r in paired]),
            'image_2d_gap_same_supported_frames_mm':stats([r['closure']['free_signed_z_gap_mm'] for r in paired]),
            'hard_constraint_required_pixel_shift':stats([r['closure']['hard_constraint_required_pixel_shift'] for r in goodcross]),
            'conditional_crossing_line_u_px':stats([r['closure']['image_only_line_uncertainty_px'] for r in goodcross]),
            'soft_prior_gap_mm':stats([r['closure']['soft_signed_z_gap_mm'] for r in goodcross]),
            'free_gap_all_image_accepted_mm':stats([r['closure']['free_signed_z_gap_mm'] for r in goodcross]),
            'hard_prior_gap_mm':stats([r['closure']['hard_signed_z_gap_mm'] for r in goodcross]),
            'added_point_u_xyz_conditional_mm':stats(arrays['u_xyz_conditional_mm'][valid]),
            'ply':str(out/f'{batch}_crossing_recovered.ply'),'original_points_unchanged':True}
        save(out/f'{batch}_details.json',records);print(json.dumps({batch:batch_results[batch]}),flush=True)
    if inputs!=frozen_inputs():raise ValueError('Calibration changed')
    for p,h in hashes.items():
        if sha(p)!=h:raise ValueError('Source changed: '+p)
    report={'status':'offline_candidate_complete','protocol':protocol,'batches':batch_results,'raw_images_verified':raw_count,'failures':failures,
            'source_hashes_unchanged':hashes,'calibration_hashes_unchanged':True,'hardware_accessed':False,'calibration_activated':False,
            'limits':['Image overlap is a 3D correspondence only on the same visible opaque surface, not at occlusions or mixed depth.',
                      'Points estimated by overlapping patches are correlated; conditional covariance is not total uncertainty.',
                      'Closure after forcing the projected plane-intersection line is guaranteed by construction, not evidence of calibrated accuracy.',
                      'No independent dimensional/shape ground truth; no new board or exposure data. No geometric rejection or surface interpolation.',
                      'Original two-plane discrepancy, original motion/time limitations, and non-360 coverage remain.']}
    save(out/'report.json',report);print(json.dumps({'output':str(out),'status':report['status']}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
