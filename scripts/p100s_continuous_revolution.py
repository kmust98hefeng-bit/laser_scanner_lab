"""Separate, explicitly requested full-circle experiment after short validation.

Never alters drive limits, the normal five-second entry, or calibration files.
One signed reference, an encoder target, a 362-degree hard envelope, and 120 s
deadline bound this experiment. Angle is inferred from frozen optical calibration.
"""
import hashlib
import json
import math
from pathlib import Path
from capture_cup_continuous_trial import frozen_inputs
from p100s_factory_timed_trial import load_verified_trial, _run_reference_envelope
from scanner_app.core import ROOT


def require_long_motion_acceptance():
    # Automatic approval rejected the first full-circle launch before a process
    # was created. User then explicitly chose preparation of long-motion tests,
    # not a segmented scan. No live long-motion path is enabled by these files.
    raise RuntimeError('Long-motion live execution disabled: automatic approval rejected expansion beyond 5 s/9 motor turns; prepare independent long-motion acceptance first')


def prepare_revolution(validation_path, site_confirmation):
    if not site_confirmation or not site_confirmation.strip():
        raise ValueError('Full-circle site confirmation required')
    validation_path=Path(validation_path)
    payload=validation_path.read_bytes();validation=json.loads(payload)
    if (validation.get('role')!='new_capture_frozen_delay_validation'
            or validation.get('timing_gate_passed') is not True
            or validation.get('geometry_parameters_modified') is not False):
        raise ValueError('Independent frozen-delay validation must pass first')
    residual=validation['evaluated_reprojection_px'];audit=validation['timing_audit']
    if (residual['rms']>.4 or residual['p95']>.8
            or audit['camera_latch_windows_ms']['max']>1.8
            or audit['encoder_wire_model_windows_ms']['max']>6
            or abs(validation['estimated_encoder_time_query_shift_s'])>=.05):
        raise ValueError('Independent timing evidence exceeds frozen gates')
    source_path=Path(validation['source_report']);source_payload=source_path.read_bytes()
    source=json.loads(source_payload)
    inputs=frozen_inputs()
    if source['inputs']!=inputs or source['inputs_after']!=inputs:
        raise ValueError('Calibration differs from independent validation')
    motion=source['motion']
    if (source['status']!='short_motion_complete_pending_image_timing_analysis'
            or motion['status']!='motor_motion_and_stop_verified'
            or not motion['cleanup_stop']['confirmed'] or not motion.get('restored_parameters')
            or source['synchronized_capture_enabled'] is not True):
        raise ValueError('Short motion and stop evidence incomplete')
    axis=json.loads(Path(inputs['axis']['path']).read_text())
    degrees_per_count=axis['encoder_angle_model']['degrees_per_count']
    if not 1e-6<degrees_per_count<1e-3:raise ValueError('Unexpected encoder scale')
    profile=load_verified_trial(ROOT/'configs/turntable_motion_guard.json')
    direction=1 if source['requested_motor_rpm']>0 else -1
    return profile, {'kind':'single_continuous_revolution_experiment',
        'validation':{'path':str(validation_path.resolve()),'sha256':hashlib.sha256(payload).hexdigest()},
        'short_capture':{'path':str(source_path),'sha256':hashlib.sha256(source_payload).hexdigest()},
        'inputs':inputs,'site_confirmation':site_confirmation,'direction':direction,
        'target_degrees':360.,'maximum_degrees':362.,'maximum_seconds':120.,
        'target_counts':math.ceil(360/degrees_per_count),
        'maximum_counts':math.floor(362/degrees_per_count),
        'degrees_per_count':degrees_per_count,
        'encoder_time_query_shift_s':validation['estimated_encoder_time_query_shift_s'],
        'angle_provenance':'frozen optical motor-encoder relation, not independent table-angle metrology'}


def run_revolution(drive,log,profile,plan,cancel_event,on_sample):
    if plan['kind']!='single_continuous_revolution_experiment':raise ValueError('Invalid plan')
    checked_profile,checked_plan=prepare_revolution(plan['validation']['path'],plan['site_confirmation'])
    if profile!=checked_profile or plan!=checked_plan:raise ValueError('Revolution plan/evidence changed')
    require_long_motion_acceptance()
    return _run_reference_envelope(drive,log,profile,direction=plan['direction'],
        seconds=plan['maximum_seconds'],max_counts=plan['maximum_counts'],
        target_counts=plan['target_counts'],cancel_event=cancel_event,on_sample=on_sample)
