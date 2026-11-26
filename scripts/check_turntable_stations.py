"""Check optical angles at requested stops from calibrated checkerboard poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from check_turntable_axis_coverage import load_groups, relative
from check_turntable_short_start import fixed_reference_evidence


def check_stations(report, stations, tolerance_deg, *, round_trip=False, axis_normal_camera=None):
    """Use an independent signed normal if supplied, otherwise learn forward from the first stop."""
    if not np.isfinite(tolerance_deg) or not 0 < tolerance_deg < 2.5:
        raise ValueError('Angular tolerance must be positive and less than half a 5-degree step')
    targets = (0, 5, 0) if round_trip else (0, 5, 10, 15, 20, 25)
    if round_trip and (len(stations) != 3 or len(set(stations)) != 3):
        raise ValueError('Round trip requires three distinct sessions at 0, 5, and 0 degrees')
    if round_trip and axis_normal_camera is None:
        raise ValueError('Round trip requires an independently measured platter normal for direction')
    if not round_trip and (not 2 <= len(stations) <= len(targets) or len(stations) != len(set(stations))):
        raise ValueError('Specify distinct sessions in order, starting with 0 and 5 degrees')
    groups = load_groups(report)
    if set(stations) != groups.keys() or tuple(groups) != tuple(stations):
        raise ValueError('List every pose session once in acquisition order')

    zero = groups[stations[0]]
    fixed_axis = axis_normal_camera is not None
    forward = None
    if fixed_axis:
        normal = np.asarray(axis_normal_camera, dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal), 1):
            raise ValueError('Expected a finite unit camera-coordinate platter normal')
        forward = -normal
    results = []
    for index, (target, name) in enumerate(zip(targets, stations)):
        pose = groups[name]
        rotation, _ = relative(zero, pose)
        vector = Rotation.from_matrix(rotation).as_rotvec(degrees=True)
        magnitude = float(np.linalg.norm(vector))
        scatter = pose['rotation_scatter_deg']
        extra = {}
        if index == 0:
            accepted = scatter <= tolerance_deg
            angle = 0.0
            off_axis = None
        elif round_trip and index == 2:
            departure = groups[stations[1]]
            leg_rotation, _ = relative(departure, pose)
            leg_vector = Rotation.from_matrix(leg_rotation).as_rotvec(degrees=True)
            leg_angle = None if forward is None else float(leg_vector @ forward)
            angle = magnitude if forward is None else float(vector @ forward)
            off_axis = None if forward is None else float(np.linalg.norm(vector - angle * forward))
            leg_off_axis = (None if forward is None else
                            float(np.linalg.norm(leg_vector - leg_angle * forward)))
            uncertainty = zero['rotation_scatter_deg'] + scatter
            leg_uncertainty = departure['rotation_scatter_deg'] + scatter
            accepted = (forward is not None and magnitude + uncertainty <= tolerance_deg
                        and abs(leg_angle + 5) + leg_uncertainty <= tolerance_deg
                        and leg_off_axis + leg_uncertainty <= tolerance_deg)
            extra = {'return_target_displacement_deg': -5.0, 'return_displacement_deg': leg_angle,
                     'return_off_axis_rotation_deg': leg_off_axis, 'return_pose_error_deg': magnitude,
                     'return_rotation_magnitude_deg': float(np.linalg.norm(leg_vector))}
        else:
            uncertainty = zero['rotation_scatter_deg'] + scatter
            if (not fixed_axis and target == 5 and results[0]['optical_pass']
                    and abs(magnitude - target) + uncertainty <= tolerance_deg):
                forward = vector / magnitude
            if fixed_axis:
                angle = float(vector @ forward)
            else:
                angle = magnitude if forward is None or vector @ forward >= 0 else -magnitude
            off_axis = None if forward is None else float(np.linalg.norm(vector - (vector @ forward) * forward))
            accepted = (forward is not None and abs(angle - target) + uncertainty <= tolerance_deg
                        and off_axis + uncertainty <= tolerance_deg)
        results.append({'target_deg': target, 'session': name, 'measured_angle_deg': angle,
                        'rotation_magnitude_deg': magnitude,
                        'off_axis_rotation_deg': off_axis, 'rotation_scatter_deg': scatter,
                        'frame_count': pose['frame_count'], 'optical_pass': accepted, **extra})
    fixed_references = (fixed_reference_evidence([Path(f['path']) for f in report['frames']], ordered_capture=True)
                        if round_trip else None)
    optical_pass = all(row['optical_pass'] for row in results)
    if fixed_references is not None:
        optical_pass &= fixed_references['fixed_references_pass']
    return {
        'status': 'optical_pass' if optical_pass else 'optical_fail',
        **({'fixed_references': fixed_references} if round_trip else {}),
        'tolerance_deg': tolerance_deg,
        'stations': results,
        'remaining_targets_deg': targets[len(stations):],
        'forward_axis_camera': None if forward is None else forward.tolist(),
        'axis_source': 'independent_platter_normal' if fixed_axis else 'first_accepted_forward_stop',
        'limitations': ('The independent surface normal is a direction prior. Positive motor rotation is '
                        'opposite to the upward camera-frame normal. ' if fixed_axis else
                        'The first accepted 5-degree stop defines positive direction. ') +
                       'Scatter is an empirical repeatability check, not absolute accuracy. Closure checks '
                       'orientation. Verify camera rigidity, board mounting, drive faults, and stop state separately.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('poses', type=Path)
    parser.add_argument('--sessions', nargs='+', required=True, metavar='SESSION',
                        help='Session names in acquisition order')
    parser.add_argument('--round-trip', action='store_true',
                        help='Check three sessions at 0, +5, and 0 degrees; default checks an increasing sequence')
    parser.add_argument('--axis-prior', type=Path,
                        help='Independent counterbore normal report in the same camera frame; required for round trip')
    parser.add_argument('--tolerance-deg', type=float, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.poses.read_text(encoding='utf-8'))
        normal = None
        if args.axis_prior is not None:
            fit = json.loads(args.axis_prior.read_text(encoding='utf-8'))['fits'][0]
            prior, = (root for root in fit['roots'] if root['index'] == fit['lower_reprojection_root_index'])
            normal = prior['platter_normal_camera_up']
        report = check_stations(data, args.sessions, args.tolerance_deg, round_trip=args.round_trip,
                                axis_normal_camera=normal)
    except (OSError, KeyError, IndexError, TypeError, ValueError, cv2.error) as error:
        report = {'status': 'failed', 'error': str(error)}
    report['source'] = str(args.poses.resolve())
    if args.axis_prior is not None:
        report['axis_prior'] = str(args.axis_prior.resolve())
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"{report['status']}: {args.report.resolve()}")
    return int(report['status'] != 'optical_pass')


if __name__ == '__main__':
    raise SystemExit(main())
