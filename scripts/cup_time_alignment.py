"""Offline optical validation of exposure-to-encoder timing, fixed geometry.

Cup texture depths use stopped endpoints only. Moving observations fit a single
clock delay (training split) or validate a frozen delay on a new capture.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scanner_app.core import ROOT, run_id
from p100s_internal_speed import encoder_phase_delta


def stats(values):
    x=np.asarray(values,dtype=float)
    return {'count':int(x.size),'rms':float(np.sqrt(np.mean(x*x))),
            'median':float(np.median(x)),'p95':float(np.percentile(x,95)),
            'max':float(np.max(x))}


def sync_data(source):
    directory=Path(source['capture_dir'])
    camera=json.loads((directory/'camera_report.json').read_text(encoding='utf-8'))
    clock=json.loads((directory/'exposure_clock.json').read_text(encoding='utf-8'))
    if camera['status']!='captured':raise ValueError('Incomplete image run')
    frames=camera['frames'];freq=clock['frequency_hz']
    latch=clock['latches'];lt=np.array([x['ticks']/freq for x in latch])
    lo=np.array([x['command_start_qpc_ns']/1e9 for x in latch])
    hi=np.array([x['command_end_qpc_ns']/1e9 for x in latch])
    offsets=(lo+hi)/2-lt
    events=clock['events'];starts=[e for e in events if e['name']=='ExposureStart']
    ends=[e for e in events if e['name']=='ExposureEnd']
    frame_times=[];matches=[];used=set()
    for frame in frames:
        dt=np.array([abs(e['ticks']-frame['device_timestamp_ticks'])/freq for e in starts])
        index=int(dt.argmin())
        if dt[index]>5e-6 or index in used:raise ValueError('Exposure-start event match is ambiguous or missing')
        used.add(index);start=starts[index]
        candidates=[e for e in ends if .0075<(e['ticks']-start['ticks'])/freq<.0095]
        if len(candidates)!=1:raise ValueError('Exposure-end event match is ambiguous or missing')
        end=candidates[0]
        # Explicit sensor integration setting; observed end-event latency is kept
        # separately instead of silently redefining the requested 8 ms exposure.
        midpoint=start['ticks']/freq+frame['settings_readback']['ExposureTime']/2e6
        if not lt[0]<=midpoint<=lt[-1]:raise ValueError('Exposure is outside clock latch span')
        host=midpoint+np.interp(midpoint,lt,offsets)
        frame_times.append(host)
        matches.append({'frame_number':frame['frame_number'],'exposure_midpoint_qpc_s':host,
            'frame_to_start_event_us':float(dt[index]*1e6),
            'start_end_event_duration_ms':(end['ticks']-start['ticks'])/freq*1000})
    raw=source['encoder_timing_samples']
    phases=[x['encoder_phase'] for x in raw]
    counts=np.r_[0,np.cumsum([encoder_phase_delta(a,b) for a,b in zip(phases,phases[1:])])]
    enc_lo=np.array([x['request_wire_end_estimate_ns']/1e9 for x in raw])
    enc_hi=np.array([x['reply_start_latest_ns']/1e9 for x in raw])
    if np.any(enc_hi<enc_lo):raise ValueError('Inconsistent serial request/response wire-time bracket')
    times=(enc_lo+enc_hi)/2
    audit={'event_matches':matches,'camera_latch_windows_ms':stats((hi-lo)*1000),
           'camera_offset_spread_ms':float(np.ptp(offsets)*1000),
           'encoder_wire_model_windows_ms':stats((enc_hi-enc_lo)*1000),
           'encoder_model':'request wire completion to latest possible response start; register update delay optically checked'}
    return frames,np.array(frame_times),times,counts,audit


def texture_tracks(frames):
    images=[]
    for row in frames:
        path=Path(row['image'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['image_sha256']:raise ValueError('Raw hash changed')
        images.append(cv2.imread(str(path),0))
    # Freeze the lower printed band for subsequent independent captures. The
    # initial broad exploratory patch included moving laser/ink intersections,
    # which are not persistent physical texture correspondences.
    mask=np.zeros_like(images[0]);mask[1300:1640,1150:1660]=255
    mask[cv2.dilate((images[0]>100).astype('uint8'),np.ones((25,25),np.uint8))>0]=0
    points=cv2.goodFeaturesToTrack(images[0],maxCorners=180,qualityLevel=.02,minDistance=12,mask=mask,blockSize=7)
    if points is None:raise ValueError('No texture')
    tracks=[points[:,0].copy()];valid=np.ones(len(points),bool)
    for i in range(1,len(images)):
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(images[i-1],images[i],points,None,winSize=(25,25),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
        back,ok2,_=cv2.calcOpticalFlowPyrLK(images[i],images[i-1],nxt,None,winSize=(25,25),maxLevel=3)
        valid&=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm((back-points)[:,0],axis=1)<.5)
        points=nxt;tracks.append(nxt[:,0].copy())
    # A separate direct endpoint match must agree with the chained tracker.
    # This uses images only, before depth, encoder angle, or delay estimation.
    initial=np.asarray(tracks[0],np.float32).reshape(-1,1,2)
    direct,ok,_=cv2.calcOpticalFlowPyrLK(images[0],images[-1],initial,None,winSize=(31,31),maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,.001))
    back,ok2,_=cv2.calcOpticalFlowPyrLK(images[-1],images[0],direct,None,winSize=(31,31),maxLevel=4)
    valid&=ok[:,0].astype(bool)&ok2[:,0].astype(bool)
    valid&=(np.linalg.norm((back-initial)[:,0],axis=1)<.5)
    valid&=(np.linalg.norm(direct[:,0]-tracks[-1],axis=1)<.5)
    if valid.sum()<40:raise ValueError(f'Too few complete texture tracks: {valid.sum()} of {len(valid)}; requires at least 40')
    return np.asarray(tracks)[:,valid], np.flatnonzero(valid)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--frozen-delay-report',type=Path)
    args=parser.parse_args()
    source=json.loads(args.report.read_text(encoding='utf-8'))
    output=ROOT/'results/scans'/(run_id()+'_cup_time_alignment');output.mkdir(parents=True)
    if source['motion']['status']!='motor_motion_and_stop_verified':raise ValueError('Motion not verified')
    frames,ft,et,counts,audit=sync_data(source)
    intr=json.loads(Path(source['inputs']['intrinsics']['path']).read_text())
    axis=json.loads(Path(source['inputs']['axis']['path']).read_text())
    K=np.array(intr['camera_matrix']);dist=np.array(intr['distortion'])
    a=np.array(axis['axis_camera']);c=np.array(axis['point_camera_mm'])
    scale=axis['encoder_angle_model']['radians_per_count'];angles=counts*scale
    try:
        uv,ids=texture_tracks(frames)
    except ValueError as exc:
        report={'status':'insufficient_optical_validation_evidence','source_report':str(args.report.resolve()),
            'role':'new_capture_frozen_delay_validation' if args.frozen_delay_report else 'clock_delay_training_and_disjoint_holdout',
            'frozen_delay_report':str(args.frozen_delay_report.resolve()) if args.frozen_delay_report else None,
            'geometry_parameters_modified':False,'error':str(exc),'timing_gate_passed':False,
            'evaluated_reprojection_px':None,'timing_audit':audit,'texture_roi_xyxy':[1150,1300,1660,1640],
            'note':'Timing events remain audited; optical acceptance is not passed and no thresholds/ROI were relaxed.'}
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(output/'report.json');print(json.dumps(report['error']));return
    before=[i for i,f in enumerate(frames) if f['capture_phase']=='before']
    after=[i for i,f in enumerate(frames) if f['capture_phase']=='after_verified_stop']
    if len(before)!=3 or len(after)!=3:raise ValueError('Need both stopped endpoints')
    first=np.mean(uv[before],axis=0);last=np.mean(uv[after],axis=0)
    theta=float(np.mean(angles[-3:]))
    R=cv2.Rodrigues(a*theta)[0];t=c-R@c
    u0=cv2.undistortPoints(first.reshape(-1,1,2),K,dist)[:,0]
    u1=cv2.undistortPoints(last.reshape(-1,1,2),K,dist)[:,0]
    rays0=np.c_[u0,np.ones(len(u0))];rays1=np.c_[u1,np.ones(len(u1))]
    xyz=[]
    for x,y in zip(rays0,rays1):
        z=np.linalg.lstsq(np.c_[R@x,-y],-t,rcond=None)[0]
        if z.min()<=0:raise ValueError('Stopped-endpoint triangulation behind camera')
        xyz.append(x*z[0])
    xyz=np.asarray(xyz)
    def project(angle):
        rotation=cv2.Rodrigues(a*angle)[0]
        transformed=(xyz-c)@rotation.T+c
        return cv2.projectPoints(transformed,np.zeros(3),np.zeros(3),K,dist)[0][:,0]
    moving=np.array([i for i,f in enumerate(frames) if f['capture_phase']=='during_trial'
                     and et[0]+.06<ft[i]<et[-1]-.06])
    # Keep the same predeclared central 15--85% angular interval for fitting and
    # validation. Boundary frames remain reported, not extrapolated.
    approx=np.interp(ft[moving],et,angles)
    central=moving[(approx/theta>.15)&(approx/theta<.85)]
    train_frames=central[::2];test_frames=central[1::2]
    train_points=ids%2==0;test_points=~train_points
    if len(train_frames)<5 or min(train_points.sum(),test_points.sum())<15:raise ValueError('Insufficient disjoint validation data')
    def residual(delay,frame_ids,point_mask):
        result=[]
        for i in frame_ids:
            if not et[0]<=ft[i]+delay<=et[-1]:raise ValueError('No extrapolation allowed')
            predicted=project(float(np.interp(ft[i]+delay,et,angles)))
            result.append((predicted-uv[i])[point_mask])
        return np.asarray(result)
    if args.frozen_delay_report:
        previous=json.loads(args.frozen_delay_report.read_text(encoding='utf-8'))
        delay=previous['estimated_encoder_time_query_shift_s']
        role='new_capture_frozen_delay_validation'
        evaluated=residual(delay,central,np.ones(len(ids),bool))
    else:
        # Robust objective limits isolated LK errors; no geometric parameters,
        # depths, laser models, frame transforms or scales are optimized here.
        def loss(delay):
            r=residual(delay,train_frames,train_points)
            return np.mean(2*.5**2*(np.sqrt(1+(r/.5)**2)-1))
        fit=minimize_scalar(loss,bounds=(-.06,.06),method='bounded',options={'xatol':1e-7})
        delay=float(fit.x);role='clock_delay_training_and_disjoint_holdout'
        evaluated=residual(delay,test_frames,test_points)
    norms=np.linalg.norm(evaluated,axis=-1)
    zero=residual(0,central,np.ones(len(ids),bool))
    receive=[]
    for i in central:
        stamp=frames[i]['received_perf_counter_ns']/1e9
        receive.append(project(float(np.interp(stamp,et,angles)))-uv[i])
    end_res=np.r_[np.linalg.norm(project(0)-first,axis=1),np.linalg.norm(project(theta)-last,axis=1)]
    report={'source_report':str(args.report.resolve()),'role':role,
        'frozen_delay_report':str(args.frozen_delay_report.resolve()) if args.frozen_delay_report else None,
        'estimated_encoder_time_query_shift_s':delay,
        'shift_convention':'query encoder interpolation at exposure midpoint QPC + shift',
        'geometry_parameters_modified':False,'texture_depths':'triangulated from stopped endpoints only',
        'texture_roi_xyxy':[1150,1300,1660,1640],
        'texture_qc':'image-only forward/backward LK <=0.5 px each step and direct-vs-chain endpoint <=0.5 px; no rejection by 3D or timing error',
        'complete_tracks':len(ids),'central_frame_count':len(central),
        'endpoint_reprojection_px':stats(end_res),'evaluated_reprojection_px':stats(norms),
        'zero_shift_central_reprojection_px':stats(np.linalg.norm(zero,axis=-1)),
        'receive_time_central_reprojection_px':stats(np.linalg.norm(receive,axis=-1)),
        'timing_audit':audit,'engineering_gate':{'holdout_rms_px':.4,'holdout_p95_px':.8,
        'max_camera_latch_ms':1.8,'max_encoder_wire_model_ms':6,'max_abs_delay_s':.05},
        'scope':'experimental timing consistency gate; not absolute XYZ accuracy or full-circle acceptance'}
    report['timing_gate_passed']=(report['evaluated_reprojection_px']['rms']<=.4
        and report['evaluated_reprojection_px']['p95']<=.8
        and audit['camera_latch_windows_ms']['max']<=1.8
        and audit['encoder_wire_model_windows_ms']['max']<=6 and abs(delay)<.05)
    np.savez_compressed(output/'texture_tracks.npz',uv=uv,point_ids=ids,xyz_from_endpoints=xyz,
                        exposure_qpc_s=ft,encoder_qpc_s=et,encoder_angles_rad=angles)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(output/'report.json')
    print(json.dumps({k:report[k] for k in ('role','estimated_encoder_time_query_shift_s',
        'endpoint_reprojection_px','evaluated_reprojection_px','zero_shift_central_reprojection_px',
        'receive_time_central_reprojection_px','timing_gate_passed')}))


if __name__=='__main__':main()
