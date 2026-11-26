"""A separately reviewed 10 s acceptance proposal after a real 5 s stream pass.

This does not unlock full-circle execution or amend the original 5 s profile.
Live invocation still requires tool permission review of the exact new envelope.
"""
import hashlib
import json
from pathlib import Path
from capture_cup_continuous_trial import frozen_inputs
from p100s_factory_timed_trial import load_verified_trial,_run_reference_envelope
from scanner_app.core import ROOT


def prepare_ten_second_acceptance(audit_path,site_confirmation):
    if not site_confirmation or not site_confirmation.strip():raise ValueError('Current site confirmation required')
    path=Path(audit_path).resolve();payload=path.read_bytes();audit=json.loads(payload)
    inputs=frozen_inputs()
    if (audit['status']!='passed' or not audit['checks'] or not all(audit['checks'].values())
        or audit['requested_seconds']!=5 or audit['requested_motor_rpm']!=-100
        or audit['inputs']!=inputs):
        raise ValueError('Passed reverse five-second synchronized streaming acceptance required')
    records={}
    for name,source in audit['evidence'].items():
        data=Path(source['path']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=source['sha256']:raise ValueError('Five-second evidence changed')
        records[name]=json.loads(data)
    capture=records['capture'];motion=capture['motion'];alignment=records['alignment']
    if (capture['requested_seconds']!=5 or not capture['streaming_storage']
        or capture['inputs']!=inputs or capture['inputs_after']!=inputs
        or motion['status']!='motor_motion_and_stop_verified' or not motion['cleanup_stop']['confirmed']
        or not alignment['timing_gate_passed'] or alignment['role']!='new_capture_frozen_delay_validation'):
        raise ValueError('Incomplete five-second physical evidence')
    camera=json.loads(Path(capture['camera_report']).read_text(encoding='utf-8'))
    if camera['status']!='captured' or camera['captured_frame_count']!=len(camera['frames']):raise ValueError('Incomplete raw stream')
    for row in camera['frames']:
        if hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()!=row['image_sha256']:
            raise ValueError('Raw stream hash changed')
    profile=load_verified_trial(ROOT/'configs/turntable_motion_guard.json')
    plan={'kind':'ten_second_acceptance_proposal_after_five_second_hardware_pass',
        'audit':{'path':str(path),'sha256':hashlib.sha256(payload).hexdigest()},
        'inputs':inputs,'site_confirmation':site_confirmation,'direction':-1,
        'reference_motor_rpm':-100,'duration_limit_s':10,'travel_limit_motor_revolutions':18,
        'maximum_counts':18*131072,'speed_stop_motor_rpm':120,
        'zero_offset_limit_counts':80,'last_three_span_counts':8,
        'scope':'one new 10-second acceptance run only; no 30-second/full-circle permission',
        'prior_full_circle_rejection_remains_in_force':True}
    return profile,plan


def run_ten_second_acceptance(drive,log,profile,plan,cancel_event,on_sample):
    checked_profile,checked_plan=prepare_ten_second_acceptance(plan['audit']['path'],plan['site_confirmation'])
    if profile!=checked_profile or plan!=checked_plan:raise ValueError('Ten-second proposal/evidence changed')
    result=_run_reference_envelope(drive,log,profile,direction=-1,seconds=10,
        max_counts=18*131072,cancel_event=cancel_event,on_sample=on_sample,require_sustained_progress=True)
    result['envelope_kind']='ten_second_acceptance_after_five_second_hardware_pass'
    return result
