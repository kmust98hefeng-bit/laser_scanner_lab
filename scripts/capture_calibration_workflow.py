"""Strict workflow adapter for existing 2-second rotate/stop/check/capture trials.

This adapter never controls laser power. It binds one explicitly confirmed scene
to one requested mode/direction/station count, uses the unchanged motion guard,
and routes cancellation through the existing verified stop/restore primitive.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from scanner_app.core import ROOT

REQUIRED_SITE_FIELDS = ('board_fixed', 'travel_clear', 'operator_at_estop',
                        'independent_link_loss_stop_available', 'camera_lens_fixed')
REQUEST_KEYS = {'schema_version', 'request_id', 'mode', 'direction', 'stations',
                'laser_state', 'confirmed_utc', 'confirmation_text', 'site'}


def workspace_path(value, root=ROOT, *, must_exist=True):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('A workspace path is required')
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Workflow paths must stay inside the workspace')
    if must_exist and (not path.is_file() or path.stat().st_size > 65536):
        raise ValueError('Request must be an existing JSON file of at most 64 KiB')
    return path


def validate_request(request, now=None):
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        raise ValueError('Unexpected or missing workflow request fields')
    if type(request['schema_version']) is not int or request['schema_version'] != 1:
        raise ValueError('Unsupported request schema')
    if not isinstance(request['request_id'], str) or not re.fullmatch(r'[a-zA-Z0-9_-]{8,80}', request['request_id']):
        raise ValueError('Invalid request id')
    if request['mode'] not in ('intrinsics', 'laser', 'axis'):
        raise ValueError('Only intrinsics/laser/axis stopped-station capture is supported')
    if request['direction'] not in ('forward', 'reverse'):
        raise ValueError('Invalid accepted direction')
    if type(request['stations']) is not int or not 1 <= request['stations'] <= 11:
        raise ValueError('Stations must stay within the existing 1–11 station envelope')
    expected = 'both_on' if request['mode'] == 'laser' else 'off'
    if request['laser_state'] != expected:
        raise ValueError(f"{request['mode']} requires operator-confirmed laser_state={expected}")
    if (not isinstance(request['site'], dict) or set(request['site']) != set(REQUIRED_SITE_FIELDS)
            or any(request['site'][k] is not True for k in REQUIRED_SITE_FIELDS)):
        raise ValueError('Every current site condition must be explicitly confirmed true')
    if (not isinstance(request['confirmation_text'], str)
            or not 1 <= len(request['confirmation_text'].strip()) <= 1000):
        raise ValueError('Operator confirmation text is required')
    if not isinstance(request['confirmed_utc'], str):
        raise ValueError('Timezone-aware confirmation timestamp is required')
    try:
        stamp = datetime.fromisoformat(request['confirmed_utc'].replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError('Invalid confirmation timestamp') from exc
    if stamp.utcoffset() is None:
        raise ValueError('Confirmation timestamp must have a timezone')
    now = now or datetime.now(timezone.utc)
    age = (now - stamp).total_seconds()
    if age < 0:
        raise ValueError('Confirmation timestamp is in the future; check the recording clock/timezone')
    return dict(request)


def capture_arguments(request, cancel_file=None):
    args = ['--mode', request['mode'], '--direction', request['direction'],
            '--stations', str(request['stations']), '--serial', 'DB3020797',
            '--site-confirmation', request['confirmation_text'].strip()]
    if request['mode'] == 'laser':
        args.append('--laser-aware-stability')
    if cancel_file is not None:
        args.extend(['--cancel-file', str(cancel_file)])
    return args


def execute_request(request_file, cancel_file=None, *, root=ROOT, capture_main=None,
                    load_guard=None, now=None, cancel_event=None, on_progress=None):
    request_file = workspace_path(request_file, root)
    payload = request_file.read_bytes()
    request = validate_request(json.loads(payload), now)
    cancel = workspace_path(cancel_file, root, must_exist=False) if cancel_file is not None else None
    if (cancel is not None and cancel.exists()) or (cancel_event is not None and cancel_event.is_set()):
        raise InterruptedError('Cancelled before hardware initialization')
    if load_guard is None:
        from p100s_factory_timed_trial import load_verified_trial
        load_guard = load_verified_trial
    guard_path = Path(root) / 'configs/turntable_motion_guard.json'
    profile = load_guard(guard_path)  # Read-only acceptance check before dispatch.
    if (profile['planned_seconds_per_direction'] != 5.0
            or profile['max_travel_motor_revolutions'] != 9
            or profile['host_stop_motor_rpm'] != 120):
        raise ValueError('Existing 5-second/9-revolution motion guard is required')
    # One request may dispatch at most one hardware acquisition. Failures are retained;
    # retries require a new concrete scene-bound request rather than implicit retry.
    claims = Path(root) / 'results/calibration_workflow_motion_requests'
    claims.mkdir(parents=True, exist_ok=True)
    claim = claims / (request['request_id'] + '.json')
    context = {'request': request, 'request_file': str(request_file),
               'request_sha256': hashlib.sha256(payload).hexdigest(),
               'guard_path': str(guard_path), 'hardware_motion_validated_this_run': False,
               'profile': 'Existing 2s / +/-100 motor rpm per segment; existing guards unchanged',
               'cancellation': 'Cooperative file event; no process kill; motor primitive owns stop/restore'}
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(context, stream, indent=2, ensure_ascii=False)
    if capture_main is None:
        from capture_turntable_calibration_trial import main as capture_main
    return capture_main(capture_arguments(request, cancel), workflow_context=context,
                        cancel_event=cancel_event, on_progress=on_progress)


def main(argv=None, cancel_event=None, on_progress=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-file', type=Path, required=True)
    parser.add_argument('--cancel-file', type=Path)
    args = parser.parse_args(argv)
    try:
        return execute_request(args.request_file, args.cancel_file,
                               cancel_event=cancel_event, on_progress=on_progress)
    except InterruptedError as exc:
        print(json.dumps({'status': 'cancelled_before_hardware', 'error': str(exc)}), flush=True)
        return 130
    except Exception as exc:
        print(json.dumps({'status': 'request_rejected_or_failed', 'error': str(exc)}), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
