"""Bounded stopped stations on a predeclared planar object patch; no continuous scan."""
import argparse,json,hashlib,time
from pathlib import Path
from threading import Event
import cv2,numpy as np,serial
from hikrobot_capture import DEFAULT_IMPORT,TriggerCamera,check,enumerate_devices,load_sdk,save_frame
from p100s_factory_timed_trial import load_verified_trial,run_verified_trial,_require_idle,_encoder_span,COUNTS_PER_MOTOR_TURN,encoder_phase,encoder_phase_delta
from p100s_internal_speed import InternalDrive
from p100s_jog import Journal
from scanner_app.core import ROOT,run_id,utc_now
from gauge_block_trial_core import projected_roi,project_reference_patch,extract_object_stripes,reconstruct_stripes,stationary_features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--site-confirmation',required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--continue-from',type=Path)
    parser.add_argument('--direction',choices=('forward','reverse'),default='reverse')
    parser.add_argument('--stations',type=int,choices=range(2,13),default=7)
    parser.add_argument('--allow-stripe-gaps',action='store_true')
    args=parser.parse_args()
    if not args.site_confirmation.strip():parser.error('Current site confirmation required')
    if args.resume and args.continue_from:parser.error('Resume and continuation are mutually exclusive')
    direction=1 if args.direction=='forward' else -1
    payload=args.plan.read_bytes();plan=json.loads(payload)
    for source in plan['inputs'].values():
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError('Frozen input changed')
    key=run_id();output=ROOT/'results/scans'/(key+'_gauge_block_trial');output.mkdir(parents=True)
    directory=ROOT/'captures/gauge_block_trial'/key;directory.mkdir(parents=True)
    report={'status':'started','started_utc':utc_now(),'plan':{'path':str(args.plan.resolve()),'sha256':hashlib.sha256(payload).hexdigest()},
            'site_confirmation':args.site_confirmation,'planned_stations':args.stations,'direction':args.direction,'reference_motor_rpm':direction*100,
            'allow_stripe_gaps':args.allow_stripe_gaps,
            'reference_seconds':2,'groups':{},'stations':[],'motions':[],'laser_state':'both_on_operator_confirmed',
            'scan_scope':'bounded patch on front face; no full-object dimensional claim',
            'capture_dir':str(directory),'serial_journal':str(output/'serial.jsonl')}
    prior=None
    continuation=None
    if args.continue_from:
        previous_bytes=args.continue_from.read_bytes();continuation=json.loads(previous_bytes)
        if not continuation['stations'] or not all(m.get('status')=='motor_motion_and_stop_verified' and m.get('cleanup_stop',{}).get('confirmed') and m.get('restored_parameters') for m in continuation['motions']):
            raise ValueError('Continuation requires verified stop and restore for every previous move')
        previous_plan=json.loads(Path(continuation['plan']['path']).read_text())
        for key in ['camera_matrix','distortion','laser_planes','axis','axis_point_mm','encoder_radians_per_count','roi_reference_xyz_mm']:
            if plan[key]!=previous_plan[key]:raise ValueError('Continuation geometry changed')
        for frames in continuation['groups'].values():
            for f in frames:
                if hashlib.sha256(Path(f['image']).read_bytes()).hexdigest()!=f['image_sha256']:raise ValueError('Previous image changed')
        report['continuation_from']={'path':str(args.continue_from.resolve()),'sha256':hashlib.sha256(previous_bytes).hexdigest()}
    if args.resume:
        previous_bytes=args.resume.read_bytes();prior=json.loads(previous_bytes)
        if prior['direction']!=args.direction or prior['planned_stations']!=args.stations:raise ValueError('Resume direction/station budget changed')
        image_failure=(prior.get('error')=='Object texture was not stationary within 0.5 pixels'
                       or prior.get('error','').startswith('Missing isolated stripe proposal for '))
        resume_attempts=prior.get('resume_attempts',1 if 'resumed_from' in prior else 0)+1
        if (prior['status']!='failed' or not image_failure
                or not prior['stations'] or resume_attempts>2
                or not all(m.get('status')=='motor_motion_and_stop_verified' and m.get('cleanup_stop',{}).get('confirmed') and m.get('restored_parameters') for m in prior['motions'])):
            raise ValueError('At most two explicit resumes after verified image-only aborts are allowed')
        prior_plan=json.loads(Path(prior['plan']['path']).read_text())
        if len(prior['motions'])!=len(prior['stations']):raise ValueError('Unexpected interrupted motion count')
        for frames in prior['groups'].values():
            for frame in frames:
                if hashlib.sha256(Path(frame['image']).read_bytes()).hexdigest()!=frame['image_sha256']:
                    raise ValueError('Previous raw image changed')
        for key in ['camera_matrix','distortion','laser_planes','axis','axis_point_mm','encoder_radians_per_count','roi_reference_xyz_mm']:
            if plan[key]!=prior_plan[key]:raise ValueError('Resume geometry changed')
        report.update(resumed_from={'path':str(args.resume.resolve()),'sha256':hashlib.sha256(previous_bytes).hexdigest()},
                      resume_attempts=resume_attempts,
                      groups={s['name']:prior['groups'][s['name']] for s in prior['stations']},
                      stations=prior['stations'],motions=prior['motions'],stationary_checks=prior['stationary_checks'])
    print(output/'report.json',flush=True)
    journal=Journal(output/'serial.jsonl');sdk=camera=None;initialized=False
    try:
        profile=load_verified_trial(ROOT/'configs/turntable_motion_guard.json')
        sdk=load_sdk(DEFAULT_IMPORT);initialize=getattr(sdk.MvCamera,'MV_CC_Initialize',None)
        if initialize:check(initialize(),'Initialize');initialized=True
        devices,descriptions=enumerate_devices(sdk,'gige');matches=[d for d in descriptions if d['serial']==plan['camera_serial']]
        if len(matches)!=1:raise RuntimeError('Expected the calibrated camera')
        identity=report['camera']=matches[0];camera=TriggerCamera(sdk,devices,identity['index'],8000,0)
        with serial.Serial('COM3',9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            drive=InternalDrive(port,journal);camera.__enter__()
            window=camera.acquisition_window
            if not window or window['offset_px']!=[0,0] or window['size_px']!=plan['image_size'] or window['size_px']!=window['max_size_px']:
                raise RuntimeError('Full calibrated image window required')
            if camera.settings['ExposureTime']!=8000 or camera.settings['Gain']!=0:
                raise RuntimeError('Unexpected image settings')
            cumulative=0;local_travel=0;start_phase=None;first_index=len(report['stations']);reference_path=plan['inputs']['reference_image']['path'];stripe_gap_count=0
            if prior:
                cumulative=sum(m['settled_net_encoder_counts'] for m in prior['motions'])
                anchor=prior['groups'][prior['stations'][0]['name']][0]
                anchor_meta=json.loads(Path(anchor['image']).with_suffix('.json').read_text())
                start_phase=encoder_phase(anchor_meta['motor_feedback_before']['encoder_words'])
                reference_path=prior['groups'][f'station_{first_index:02d}'][0]['image']
                local_travel=abs(cumulative)
            if continuation:
                if 'continuation_from' in continuation:raise ValueError('Nested continuation is not supported')
                cumulative=sum(m['settled_net_encoder_counts'] for m in continuation['motions'])
                anchor=continuation['groups'][continuation['stations'][0]['name']][0]
                anchor_meta=json.loads(Path(anchor['image']).with_suffix('.json').read_text())
                start_phase=encoder_phase(anchor_meta['motor_feedback_before']['encoder_words'])
                reference_path=continuation['groups'][sorted(continuation['groups'])[-1]][0]['image']
                report['global_start_integrated_counts']=cumulative
            for index in range(first_index,args.stations):
                if index and not (prior and index==first_index):
                    motion=run_verified_trial(drive,journal,profile,direction=direction,seconds=2,cancel_event=Event())
                    report['motions'].append(motion)
                    if motion['status']!='motor_motion_and_stop_verified':raise RuntimeError(motion.get('cleanup_error') or motion.get('error') or motion['status'])
                    delta=motion['settled_net_encoder_counts'];cumulative+=delta;local_travel+=abs(delta)
                    if not 0 < delta*direction <= 4*COUNTS_PER_MOTOR_TURN or local_travel>40*COUNTS_PER_MOTOR_TURN:
                        raise RuntimeError('Object trial exceeded its segment or total travel envelope')
                    time.sleep(.6)
                label=f'station_{index:02d}';frames=report['groups'][label]=[];images=[];samples=[]
                for j in range(3):
                    before=drive.monitor();_require_idle(before);samples.append(before)
                    pixels,meta=camera.capture(timeout_ms=2500);after=drive.monitor();samples.append(after)
                    image=directory/f'{label}_{j:02d}.png'
                    meta.update(camera=identity,motor_feedback_before=before,motor_feedback_after=after,
                                laser_state='both_on_operator_confirmed',table_angle_deg=None)
                    save_frame(pixels,meta,image)
                    frames.append({'image':str(image),'image_sha256':meta['image_sha256']})
                    _require_idle(after)
                    if _encoder_span(samples)>8:raise RuntimeError('Motor encoder moved during object capture')
                    images.append(np.frombuffer(pixels,np.uint8).reshape(meta['height'],meta['width']).copy())
                phase=encoder_phase(samples[0]['encoder_words'])
                if start_phase is None:start_phase=phase
                phase_correction=encoder_phase_delta((start_phase+cumulative)%COUNTS_PER_MOTOR_TURN,phase)
                counts=cumulative+phase_correction;angle=counts*plan['encoder_radians_per_count'];polygon=projected_roi(plan,angle)
                text_polygons=[project_reference_patch(plan,p,angle) for p in plan['texture_reference_polygons_xyz_mm']] if 'texture_reference_polygons_xyz_mm' in plan else None
                stability=stationary_features(images,polygon,text_polygons)
                report.setdefault('stationary_checks',{})[label]={'encoder_span_counts':_encoder_span(samples),'features':stability,'roi_polygon_px':polygon.tolist()}
                if any(s['max_px']>.5 for s in stability):raise RuntimeError('Object texture was not stationary within 0.5 pixels')
                if index==first_index:
                    reference=cv2.imread(reference_path,0)
                    checks=stationary_features([reference,images[0],images[-1]],polygon,text_polygons)
                    report['reference_image_checks']=checks
                    if any(s['max_px']>.5 for s in checks):raise RuntimeError('Object changed since frozen patch selection')
                stripe_error=None
                try:
                    stripes=extract_object_stripes(images[0],polygon);points=reconstruct_stripes(stripes,plan)
                except ValueError as exc:
                    if not args.allow_stripe_gaps or not str(exc).startswith(('Missing isolated stripe proposal','Insufficient usable on-board stripe span')):raise
                    stripe_error=str(exc);points={}
                stripe_gap_count=stripe_gap_count+1 if stripe_error else 0
                station={'name':label,'cumulative_motor_encoder_counts':cumulative,'capture_phase_correction_counts':phase_correction,
                         'observed_motor_counts':counts,'encoder_predicted_angle_deg':float(np.degrees(angle)),
                         'angle_source':'camera-calibrated motor encoder relation; not independent table-angle metrology',
                         'roi_polygon_px':polygon.tolist(),'stripe_counts':{k:len(v) for k,v in points.items()},
                         'direction':args.direction,'stripe_error':stripe_error}
                report['stations'].append(station);journal.event('object_scan_station',**station)
                print(f'object station {index+1}/{args.stations} saved; points {station["stripe_counts"]}',flush=True)
                if stripe_gap_count>=2:raise RuntimeError('Two consecutive stations have unusable stripe coverage; stopped')
            report['final_monitor']=drive.monitor();_require_idle(report['final_monitor'])
            report['final_panel']={str(a):drive.read(a)[0] for a in (22,24,53)}
            if report['final_panel']!={'22':3,'24':100,'53':0}:raise RuntimeError('Panel profile not restored')
        report['status']='station_capture_complete'
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='failed',error=str(exc) or 'Operator interrupted')
    finally:
        if camera:
            report['camera_close_errors']=camera.close()
            if report['camera_close_errors']:report['status']='camera_release_unverified'
        if initialized:
            finalize=getattr(sdk.MvCamera,'MV_CC_Finalize',None)
            if finalize:report['sdk_finalize_code']=finalize()
        journal.close();report['finished_utc']=utc_now()
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({'status':report['status'],'error':report.get('error')},ensure_ascii=False),flush=True)
    return 0 if report['status']=='station_capture_complete' else 1


if __name__=='__main__':raise SystemExit(main())
