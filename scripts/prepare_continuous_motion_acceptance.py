"""Build a reviewable long-motion acceptance packet. NEVER opens hardware."""
import hashlib
import json
from pathlib import Path
from capture_cup_continuous_trial import frozen_inputs
from p100s_factory_timed_trial import load_verified_trial
from scanner_app.core import ROOT,run_id,utc_now


def main():
    plan_path=ROOT/'configs/continuous_motion_acceptance_plan.json'
    data=plan_path.read_bytes();plan=json.loads(data)
    if plan['status']!='preparation_only_live_long_motion_disabled':raise ValueError('Preparation-only plan required')
    inputs=frozen_inputs();baseline=load_verified_trial(ROOT/'configs/turntable_motion_guard.json')
    evidence={}
    for key in ('short_timing_validation','clock_training','final_read_only_snapshot'):
        path=ROOT/plan[key];payload=path.read_bytes()
        evidence[key]={'path':str(path),'sha256':hashlib.sha256(payload).hexdigest()}
    validation=json.loads(Path(evidence['short_timing_validation']['path']).read_bytes())
    if validation['role']!='new_capture_frozen_delay_validation' or not validation['timing_gate_passed']:
        raise ValueError('Independent short timing validation is required')
    snapshot=json.loads(Path(evidence['final_read_only_snapshot']['path']).read_bytes())
    if snapshot['status']!='read_only_snapshot_complete' or snapshot['monitor_after']['speed_rpm'] or snapshot['monitor_after']['alarm']:
        raise ValueError('Final recorded read-only snapshot was not stopped and fault-free')
    axis=json.loads(Path(inputs['axis']['path']).read_bytes())
    scale=axis['encoder_angle_model']['degrees_per_count']
    stages=[]
    for stage in plan['proposed_stages']:
        row=dict(stage)
        if 'travel_limit_motor_revolutions' in row:
            row['travel_limit_encoder_counts']=int(row['travel_limit_motor_revolutions']*131072)
            row['travel_limit_model_degrees']=row['travel_limit_encoder_counts']*scale
        row['live_execution_allowed_by_this_packet']=False
        stages.append(row)
    report={'status':'prepared_not_executed','created_utc':utc_now(),
        'hardware_connections':0,'motion_commands':0,'inputs':inputs,
        'plan':plan,'plan_path':str(plan_path),'plan_sha256':hashlib.sha256(data).hexdigest(),
        'evidence':evidence,'stages':stages,
        'short_validation_reprojection_px':validation['evaluated_reprojection_px'],
        'original_motion_profile_unchanged':baseline,
        'latest_snapshot_is_historical_not_a_live_read':True,
        'blocking_condition':'Long-motion live launch was rejected by automatic review; user selected acceptance preparation. No new envelope is enabled.'}
    output=ROOT/'results/scans'/(run_id()+'_long_motion_acceptance_preparation');output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(output/'report.json');print(json.dumps({'status':report['status'],'hardware_connections':0,'motion_commands':0}))


if __name__=='__main__':main()
