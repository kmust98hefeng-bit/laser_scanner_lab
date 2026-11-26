"""Evaluate actual motion and stop evidence from P100S diagnostic JSONL logs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid

from p100s_jog import signed16


def evaluate(samples, result, minimum_tracking_s=None):
    rpm = result['requested_motor_rpm']
    direction = 1 if rpm > 0 else -1
    requested = abs(rpm)
    if minimum_tracking_s is None:
        minimum_tracking_s = 5 if result['requested_seconds'] == 8 else 2
    times = [row['elapsed'] for row in samples]
    gaps = [b - a for a, b in zip(times, times[1:])]
    speeds = [direction * row['speed_rpm'] for row in samples]
    estimates = [row.get('encoder_estimated_motor_rpm') for row in samples[1:]]
    encoder_complete = bool(estimates) and all(value is not None and math.isfinite(value) for value in estimates)
    encoder_peak = max(map(abs, estimates)) if encoder_complete else None
    torque = [signed16(row['raw'][7]) for row in samples]
    steady_seconds = 0.0
    for elapsed, speed in reversed(list(zip(times, speeds))):
        if not requested - 1 <= speed <= requested + 1:
            break
        steady_seconds = times[-1] - elapsed

    failed = []
    if result['status'] != 'motor_motion_and_stop_verified':
        failed.append(result.get('error') or result['status'])
    if result.get('motion_interval_until_stop_attempt_s', 0) < result['requested_seconds']:
        failed.append('Stopped before the requested interval')
    if (not gaps or any(gap <= 0 or gap > .25 for gap in gaps) or
            times[0] > .35 or times[-1] < result['requested_seconds'] - .25):
        failed.append('Motion feedback is incomplete')
    if any(row['alarm'] or row['inputs'] or row['mode'] != 1 for row in samples):
        failed.append('Alarm, unexpected input, or mode change')
    if any(speed < -1 or speed > 8 for speed in speeds) or encoder_peak is None or encoder_peak > 8:
        failed.append('Speed guard evidence missing or outside bounds')
    if steady_seconds < minimum_tracking_s:
        failed.append(f'Less than {minimum_tracking_s} seconds of continuous terminal tracking within 1 motor rpm')
    for key in ('post_motion_stop', 'cleanup_stop'):
        stop = result.get(key, {})
        controls = {int(address): value for address, value in stop.get('control_readback', {}).items()}
        if (not stop.get('confirmed') or controls != {53: 0, 24: 0, 0x111: 0}
                or len(stop.get('samples', [])) < 3
                or any(row['speed_rpm'] or row['alarm'] for row in stop['samples'])):
            failed.append(f'{key} lacks verified zero-speed and zero-control readback')
    profile = result.get('observed_speed_loop')
    if profile is not None and 'observed_filters' in result:
        profile = {**profile, **result['observed_filters']}
    if profile is not None and 'trial_smoothing_ms' in result:
        profile = {**profile, 42: result['trial_smoothing_ms']}
    return {'requested_motor_rpm': rpm, 'requested_seconds': result['requested_seconds'],
            'profile': profile, 'samples': len(samples),
            'first_feedback_at_2_rpm_s': next((t for t, v in zip(times, speeds) if v >= 2), None),
            'terminal_tracking_s': round(steady_seconds, 3), 'encoder_peak_motor_rpm_est': encoder_peak,
            'torque_raw_range': [min(torque), max(torque)] if torque else None,
            'passed': not failed, 'failed_checks': failed}


def read_trials(path):
    samples = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['kind'] == 'internal_speed_feedback':
                samples.append(row)
            elif row['kind'] == 'internal_speed_result':
                if row.get('motion_trigger_attempted'):
                    yield evaluate(samples, row)
                samples = []
    if samples:
        raise ValueError(f'Motion samples without terminal record: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    args = parser.parse_args()
    report = {'trials': [], 'read_errors': []}
    for path in dict.fromkeys(path.resolve() for path in args.logs):
        try:
            report['trials'].extend({'log': str(path.resolve()), **trial} for trial in read_trials(path))
        except (ValueError, KeyError, OSError) as exc:
            report['read_errors'].append({'log': str(path.resolve()), 'error': str(exc)})
    counts = Counter(trial['requested_motor_rpm'] for trial in report['trials'])
    short_counts = Counter(trial['requested_motor_rpm'] for trial in report['trials'] if trial['requested_seconds'] == 4)
    profiles = {json.dumps(trial['profile'], sort_keys=True) for trial in report['trials']}
    report['sample_counts_by_reference'] = dict(counts)
    report['short_repeat_gate_passed'] = (
        not report['read_errors']
        and any(set(counts) == {-rpm, rpm} and short_counts[-rpm] >= 3 and short_counts[rpm] >= 3 for rpm in (4, 5))
        and len(profiles) == 1 and None not in (trial['profile'] for trial in report['trials'])
        and all(trial['passed'] for trial in report['trials'])
    )
    root = Path('results/turntable_stability')
    root.mkdir(parents=True, exist_ok=True)
    key = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
    path = root / (key + '_stability_review.json')
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(path.resolve())
    for trial in report['trials']:
        print(json.dumps(trial))
    return 0 if report['short_repeat_gate_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
