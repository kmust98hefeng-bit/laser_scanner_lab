"""Audit the two bounded loaded PA5 trials offline. Never connects to hardware."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from check_turntable_axis_coverage import load_groups, relative
from check_turntable_short_start import check as check_tracking, fixed_reference_evidence
from p100s_internal_speed import encoder_phase_delta
from p100s_pr_stage import encoder_count


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def zero_gate(run, *, standalone=False):
    samples = run.get('zero_samples', [])
    origin = run.get('origin')
    offsets = [encoder_phase_delta(origin, encoder_count(sample)) for sample in samples]
    stopped = bool(run.get('stop_verified_monotonic_ns') and run.get('stop', {}).get('confirmed'))
    if standalone and run.get('motion_attempted'):
        raise ValueError('Gate 1 must use a zero-only run')
    if any(abs(delta) > 8 for delta in offsets) or (
            not run.get('motion_attempted') and run.get('status') == 'protected_stop'):
        status = 'preflight_aborted'
    elif standalone and (len(run.get('disabled_baseline', [])) != 5 or not stopped
                         or not run.get('settled_in_bound') or not run.get('stop_encoder_deltas')
                         or run.get('settled_net_counts') is None
                         or any(abs(delta) > 8 for delta in run['stop_encoder_deltas'])
                         or run.get('status') != 'zero_reference_observed'):
        status = 'unverified'
    else:
        stability = run.get('zero_stability')
        checked = samples[-3:] if stability else samples
        status = 'passed' if len(checked) >= 3 and all(
            s['outputs'] == 26 and not (s['speed_rpm'] or s['speed_command_raw'] or s['alarm'] or s['raw'][7])
            for s in checked) else 'unverified'
        if stability and (not stability.get('optical') or (standalone and not run.get('post_disable_optical'))):
            status = 'unverified'
    return {'status': status, 'enabled_offsets_counts': offsets,
            'disabled_baseline_offsets_counts': run.get('disabled_baseline_offset_counts'),
            'post_disable_offsets_counts': run.get('stop_encoder_deltas'), 'stop_verified': stopped}


def start_gate(run, optical):
    inline_zero = zero_gate(run)
    rows = run.get('samples', [])
    stop = inline_zero['stop_verified']
    optical_check = None
    optical_trace = []
    board_change = None
    if optical is not None and Path(optical['session']).resolve() != Path(run['camera_session']).resolve():
        raise ValueError('Optical replay does not belong to the motion capture')
    if not run.get('motion_attempted'):
        status = 'not_started'
    elif not stop:
        status = 'stop_unverified'
    elif run.get('status') == 'protected_stop':
        moved = any(row['delta_counts'] > 32 for row in rows)
        status = 'started_then_protected_stop' if moved else 'protected_stop_without_resolved_start'
    else:
        status = 'tracking_unverified'
        if optical is not None:
            try:
                optical_check = check_tracking(run, optical)
            except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
                optical_check = {'reason': str(error)}
            if optical_check.get('status') == 'short_tracking_verified':
                status = 'passed'
    if optical is not None and run.get('motion_attempted'):
        command = run['start_monotonic_ns']
        optical_trace = [{'trigger_s': (f['trigger_monotonic_ns'] - command) / 1e9,
                          'received_s': (f['received_monotonic_ns'] - command) / 1e9,
                          'board_deg': -f['yaw_deg']}
                         for f in optical['frames'] if f['yaw_deg'] is not None]
        quiet = [f['board_deg'] for f in optical_trace if f['received_s'] < 0][-12:]
        settled = [f['board_deg'] for f in optical_trace if stop and f['trigger_s'] >
                   (run['stop_verified_monotonic_ns'] - command) / 1e9]
        if len(quiet) >= 4 and len(settled) >= 4:
            board_change = {'delta_deg': float(np.median(settled) - np.median(quiet)),
                            'baseline_scatter_deg': float(np.ptp(quiet)),
                            'stopped_scatter_deg': float(np.ptp(settled))}
    return {'status': status, 'inline_zero_gate': inline_zero, 'reason': run.get('error'),
            'motor_tracking_s': run.get('longest_tracking_s'), 'tracking_optics': optical_check,
            'serial_trace': [{'elapsed_s': row['elapsed_s'], 'encoder_delta_counts': row['delta_counts'],
                              'interval_rpm': row['estimated_rpm'], 'display_rpm': row['speed_rpm'],
                              'torque_pct': row['torque_pct']} for row in rows],
            'optical_board_trace': optical_trace, 'board_change_after_stop': board_change}


def optical_start_pair(pose_report, sessions):
    groups = load_groups(pose_report)
    first, second = [groups[session] for session in sessions]
    rotation, _ = relative(first, second)
    bound = float(np.degrees(Rotation.from_matrix(rotation).magnitude()))
    bound += first['rotation_scatter_deg'] + second['rotation_scatter_deg']
    paths = [Path(f['path']) for name in sessions for f in pose_report['frames']
             if Path(f['path']).parent.name == name]
    evidence = fixed_reference_evidence(paths)
    return {'rotation_plus_group_scatter_deg': bound, **evidence,
            'matched': bound <= .02 and evidence['fixed_references_pass']}


def match_starts(origins, approaches, optical_pair):
    reasons = []
    difference = encoder_phase_delta(*origins) if None not in origins else None
    if difference is None or abs(difference) > 16:
        reasons.append('encoder_start_unmatched')
    if not optical_pair or not optical_pair['matched']:
        reasons.append('optical_start_unverified_or_unmatched')
    if approaches[0] not in ('forward', 'reverse') or approaches[0] != approaches[1]:
        reasons.append('approach_unverified_or_unmatched')
    return {'reasons': reasons, 'start_matched': not reasons, 'encoder_start_difference_counts': difference,
            'approach': approaches, 'optical_start_pair': optical_pair}


def parameters_match(run, gain):
    expected = {'5': gain, '6': 150, '23': 6, '24': 0, '34': 14, '35': 65522, '42': 0}
    readback = run.get('parameter_readback', {})
    return all(readback.get(key) == value for key, value in expected.items())


def compare(motions, zero_runs, optics, approaches, optical_pair):
    starts = [start_gate(run, optical) for run, optical in zip(motions, optics)]
    zeros = [zero_gate(run, standalone=True) if run else {'status': 'unverified'} for run in zero_runs]
    matching = match_starts([run.get('origin') for run in motions], approaches, optical_pair)
    reasons = matching['reasons']
    for gain, motion, zero in zip((300, 150), motions, zero_runs):
        if not zero or not all(parameters_match(run, gain) for run in (motion, zero)):
            reasons.append(f'pa5_{gain}_parameter_readback_unverified')
        if zero and (zero.get('settled_net_counts') is None or motion.get('origin') is None or
                     abs(encoder_phase_delta((zero['origin'] + zero['settled_net_counts']) % 131072,
                                             motion['origin'])) > 16):
            reasons.append(f'pa5_{gain}_zero_and_motion_origins_unmatched')
    if any(zero['status'] != 'passed' for zero in zeros):
        reasons.append('independent_zero_gate_not_passed_for_both')
    if any(start['inline_zero_gate']['status'] != 'passed' for start in starts):
        reasons.append('inline_zero_gate_not_passed_for_both')
    readbacks = [{k: v for k, v in run.get('parameter_readback', {}).items() if k != '5'}
                 for run in (*motions, *(run for run in zero_runs if run))]
    if any(readback != readbacks[0] for readback in readbacks[1:]):
        reasons.append('non_pa5_parameter_readbacks_differ')
    traces = [start['serial_trace'] for start in starts]
    endpoints = [trace[-1]['elapsed_s'] if trace else 0 for trace in traces]
    common_end = min(endpoints)
    if (any(not trace for trace in traces) or abs(endpoints[0] - endpoints[1]) > .1
            or any(not any(f['received_s'] < 0 for f in start['optical_board_trace'])
                   or not any(f['trigger_s'] >= common_end for f in start['optical_board_trace']) for start in starts)
            or any(trace and max(trace, key=lambda row: abs(row['interval_rpm']))['elapsed_s'] > common_end
                   for trace in traces)
            or any(not start['inline_zero_gate']['stop_verified'] for start in starts)):
        reasons.append('unequal_or_incomplete_observation_window')
    return {'status': 'uncomparable' if reasons else 'paired_observations', **matching,
            'common_serial_window_end_s': common_end,
            'arms': {gain: {'zero_enable': zero, 'short_start': start} for gain, zero, start in
                     zip((300, 150), zeros, starts)}, 'angle_gate': 'not_run'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', nargs=2, type=Path, metavar='MOTION', help='PA5=300, then PA5=150')
    parser.add_argument('--check-starts', action='store_true',
                        help='Positional inputs are the two completed zero-only runs. Check starts before motion.')
    parser.add_argument('--zero', nargs=2, type=Path, help='Independent zero-only runs, same order')
    parser.add_argument('--optical', nargs=2, type=Path, help='Synchronized optical replays, same order')
    parser.add_argument('--poses', type=Path, help='Combined calibrated report of the two pre-run stationary poses')
    parser.add_argument('--sessions', nargs=2, help='Pre-run stationary capture names in the pose report, same order')
    parser.add_argument('--approach', nargs=2, choices=('forward', 'reverse', 'unknown'),
                        default=['unknown', 'unknown'], help='Verified actual approach direction before each start')
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if bool(args.poses) != bool(args.sessions) or (args.sessions and args.sessions[0] == args.sessions[1]):
        parser.error('--poses requires two distinct --sessions in PA5 order')
    pair = None
    if args.poses:
        try:
            pair = optical_start_pair(read(args.poses), args.sessions)
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            pair = {'matched': False, 'reason': str(error)}
    inputs = list(map(read, args.motion))
    if args.check_starts:
        if args.zero or args.optical:
            parser.error('--check-starts takes zero-only runs as positional inputs')
        zeros = [zero_gate(run, standalone=True) for run in inputs]
        origins = [(run['origin'] + run['settled_net_counts']) % 131072 if zero['status'] == 'passed' else None
                   for run, zero in zip(inputs, zeros)]
        result = match_starts(origins, args.approach, pair)
        if any(not parameters_match(run, gain) for run, gain in zip(inputs, (300, 150))):
            result['reasons'].append('parameter_readback_unverified')
        result.update(status='starts_matched' if not result['reasons'] else 'uncomparable', zero_gates=zeros)
    else:
        result = compare(inputs, list(map(read, args.zero)) if args.zero else [None, None],
                         list(map(read, args.optical)) if args.optical else [None, None], args.approach, pair)
    result['sources'] = {name: [str(path.resolve()) for path in getattr(args, name) or []]
                         for name in ('motion', 'zero', 'optical')}
    if args.poses:
        result['sources']['poses'] = str(args.poses.resolve())
        result['sources']['pose_sessions'] = args.sessions
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"{result['status']}: {args.report.resolve()}")
    return int(args.check_starts and result['status'] != 'starts_matched')


if __name__ == '__main__':
    raise SystemExit(main())
