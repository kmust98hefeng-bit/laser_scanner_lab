"""Read-only end-to-end audit of a stopped synchronized streaming trial."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from capture_cup_continuous_trial import frozen_inputs
from scanner_app.core import ROOT,run_id


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--alignment',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    args=parser.parse_args()
    records={};evidence={}
    for name,path in vars(args).items():
        payload=path.read_bytes();records[name]=json.loads(payload)
        evidence[name]={'path':str(path.resolve()),'sha256':hashlib.sha256(payload).hexdigest()}
    source,alignment,snapshot=(records[k] for k in ('capture','alignment','snapshot'))
    camera_path=Path(source['camera_report']);camera=json.loads(camera_path.read_text(encoding='utf-8'))
    clock_path=Path(source['capture_dir'])/'exposure_clock.json';clock=json.loads(clock_path.read_text(encoding='utf-8'))
    frames=camera['frames'];motion=source['motion'];inputs=frozen_inputs()
    checks={}
    checks['capture_success']=source['status']=='short_motion_complete_pending_image_timing_analysis'
    checks['streaming']=source.get('streaming_storage') is True
    checks['camera_complete']=camera['status']=='captured' and not camera['errors'] and len(frames)==camera['captured_frame_count']==source['saved_frames']
    checks['all_raws_complete']=True
    for row in frames:
        path=Path(row['image']);meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        gray=cv2.imread(str(path),0)
        checks['all_raws_complete'] &= (gray is not None and gray.shape==(2048,2448)
            and hashlib.sha256(path.read_bytes()).hexdigest()==row['image_sha256']==meta['image_sha256'])
    checks['no_unlisted_raws']=set(Path(f['image']).name for f in frames)==set(p.name for p in Path(source['capture_dir']).glob('frame_*.pgm'))
    checks['frame_sequence_complete']=all(b['frame_number']-a['frame_number']==1 for a,b in zip(frames,frames[1:]))
    checks['unique_exposure_matches']=len(alignment['timing_audit']['event_matches'])==len(frames) and len(clock['events'])==2*len(frames)
    checks['frozen_timing_gate']=alignment['timing_gate_passed'] and alignment['role']=='new_capture_frozen_delay_validation'
    checks['timing_windows_within_existing_gates']=(alignment['timing_audit']['camera_latch_windows_ms']['max']<=1.8
        and alignment['timing_audit']['encoder_wire_model_windows_ms']['max']<=6)
    checks['alignment_belongs_to_capture']=Path(alignment['source_report']).resolve()==args.capture.resolve()
    checks['geometry_unchanged']=source['inputs']==source['inputs_after']==inputs
    checks['motion_and_stop']=motion['status']=='motor_motion_and_stop_verified' and motion['cleanup_stop']['confirmed'] and bool(motion['restored_parameters'])
    checks['motor_travel_within_envelope']=abs(motion['settled_net_encoder_counts'])<motion['max_travel_encoder_counts']
    checks['requested_duration_complete']=abs(motion['motion_interval_until_stop_attempt_s']-source['requested_seconds'])<.02
    reads={b['start']+i:v for b in snapshot['blocks'] for i,v in enumerate(b.get('values',[]))}
    checks['independent_stop_readback']=(snapshot['status']=='read_only_snapshot_complete'
        and snapshot['motion_commands']==0 and snapshot['parameter_writes']==0
        and snapshot['monitor_after']['speed_rpm']==0 and snapshot['monitor_after']['alarm']==0
        and snapshot['monitor_after']['outputs']==18 and all(reads.get(k)==v for k,v in {53:0,22:3,24:100}.items()))
    moving=motion['motion_samples'];start=moving[0]['host_read_start_ns'];end=moving[-1]['host_read_end_ns']
    committed=sum(start<r['image_write_closed_qpc_ns']<end for r in frames)
    checks['saved_during_motion']=committed>=max(1,len([f for f in frames if f['capture_phase']=='during_trial'])-5)
    checks['writer_queue_bounded']=camera['observed_queue_high_watermark']<=8
    latency=np.array([(r['image_write_closed_qpc_ns']-r['received_perf_counter_ns'])/1e6 for r in frames])
    axis=json.loads(Path(inputs['axis']['path']).read_text())
    result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'evidence':evidence,
        'inputs':inputs,'requested_seconds':source['requested_seconds'],'requested_motor_rpm':source['requested_motor_rpm'],
        'frame_count':len(frames),'frames_written_within_motion_feedback_interval':committed,
        'writer_queue_high_watermark':camera['observed_queue_high_watermark'],
        'receive_to_image_close_ms':{'median':float(np.median(latency)),'max':float(max(latency))},
        'motor_revolutions':motion['settled_net_encoder_counts']/131072,
        'encoder_predicted_angle_deg':motion['settled_net_encoder_counts']*axis['encoder_angle_model']['degrees_per_count'],
        'optical_timing_reprojection_px':alignment['evaluated_reprojection_px'],
        'optical_validation_error':alignment.get('error'),
        'scope':'This run only; not automatic permission for a longer duration or an absolute geometric accuracy claim'}
    output=ROOT/'results/scans'/(run_id()+'_streaming_acceptance');output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(output/'report.json');print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
