"""Check measured rotary-axis coverage using one calibrated checkerboard pose report."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_groups(report):
    if report['status'] != 'complete' or 'square_mm' not in report['board']:
        raise ValueError('Expected a complete calibrated checkerboard pose report')
    groups = {}
    paths = set()
    for frame in report['frames']:
        path = Path(frame['path'])
        matrix = np.asarray(frame['board_to_camera_rotation'], dtype=float)
        origin = np.asarray(frame['board_origin_in_camera_mm'], dtype=float)
        if (path in paths or frame['pose_ambiguous'] or matrix.shape != (3, 3) or origin.shape != (3,)
                or not np.isfinite(origin).all() or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(matrix), 1, atol=1e-6)):
            raise ValueError(f'Invalid, ambiguous or duplicate pose in {path}')
        paths.add(path)
        groups.setdefault(path.parent, []).append((matrix, origin))

    poses = {}
    for session, frames in groups.items():
        if session.name in poses or len(frames) < 3:
            raise ValueError('Each distinct session must contain at least three stationary frames')
        matrices, origins = map(np.asarray, zip(*frames))
        anchor = matrices[0]
        vectors = Rotation.from_matrix(matrices @ anchor.T).as_rotvec()
        center = np.median(vectors, axis=0)
        poses[session.name] = {
            'rotation': Rotation.from_rotvec(center).as_matrix() @ anchor,
            'origin': np.median(origins, axis=0),
            'frame_count': len(frames),
            'rotation_scatter_deg': float(np.degrees(np.linalg.norm(vectors - center, axis=1).max())),
        }
    return poses


def relative(reference, pose):
    rotation = pose['rotation'] @ reference['rotation'].T
    return rotation, pose['origin'] - rotation @ reference['origin']


def fit_axis(poses):
    rotations, offsets = map(np.asarray, zip(*(relative(poses[0], pose) for pose in poses[1:])))
    matrix = (np.eye(3) - rotations).reshape(-1, 3)
    left, singular_values, right_t = np.linalg.svd(matrix, full_matrices=False)
    if singular_values[1] <= 1e-10:
        raise ValueError('Axis is unobservable from the fitting poses')
    point = right_t[:2].T @ ((left[:, :2].T @ offsets.ravel()) / singular_values[:2])
    return right_t[-1], point


def check_coverage(report, holdout, minimum_span_deg):
    if not np.isfinite(minimum_span_deg) or not 0 < minimum_span_deg <= 180:
        raise ValueError('Minimum angular span must be in (0, 180] degrees')
    groups = load_groups(report)
    if not holdout or len(holdout) != len(set(holdout)) or set(holdout) - groups.keys():
        raise ValueError('Specify existing, distinct held-out session names')
    names = [name for name in groups if name not in holdout]
    if len(names) < 4:
        raise ValueError('Need at least four fitting sessions for leave-one-session checks')
    fit_poses = [groups[name] for name in names]
    reference = fit_poses[0]
    span = float(max(np.degrees(Rotation.from_matrix(relative(a, b)[0]).magnitude())
                     for a, b in combinations(fit_poses, 2)))
    axis, point = fit_axis(fit_poses)

    leave_one_out = {}
    for index, name in enumerate(names):
        other_axis, other_point = fit_axis(fit_poses[:index] + fit_poses[index + 1:])
        cosine = np.clip(axis @ other_axis, -1, 1)
        shift = None
        if abs(cosine) > 1e-8:
            crossing = other_point + other_axis * (axis @ (point - other_point)) / cosine
            shift = float(np.linalg.norm(crossing - point))
        leave_one_out[name] = {'direction_delta_deg': float(np.degrees(np.arccos(abs(cosine)))),
                               'line_shift_at_reference_plane_mm': shift}

    held_out = {}
    for name in holdout:
        rotation, offset = relative(reference, groups[name])
        rotvec = Rotation.from_matrix(rotation).as_rotvec()
        held_out[name] = {
            'axis_equation_residual_mm': float(np.linalg.norm((np.eye(3) - rotation) @ point - offset)),
            'off_axis_rotation_deg': float(np.degrees(np.linalg.norm(rotvec - (rotvec @ axis) * axis))),
        }
    return {'status': 'geometry_review_required' if span >= minimum_span_deg else 'insufficient_fit_span',
            'fit_sessions': names, 'held_out_sessions': list(holdout), 'fit_span_deg': span,
            'requested_minimum_fit_span_deg': minimum_span_deg, 'leave_one_fit_session_out': leave_one_out,
            'held_out_residuals': held_out,
            'pose_groups': {name: {key: pose[key] for key in ('frame_count', 'rotation_scatter_deg')}
                            for name, pose in groups.items()},
            'limitations': 'Diagnostic only. Fixed camera, rigid mounting, and motion/stop acceptance require independent evidence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('poses', type=Path)
    parser.add_argument('--holdout', nargs='+', required=True, metavar='SESSION')
    parser.add_argument('--minimum-fit-span-deg', type=float, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.poses.read_text(encoding='utf-8'))
        report = check_coverage(data, args.holdout, args.minimum_fit_span_deg)
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        report = {'status': 'failed', 'error': str(error)}
    report['source'] = str(args.poses.resolve())
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"{report['status']}: {args.report.resolve()}")
    return int(report['status'] != 'geometry_review_required')


if __name__ == '__main__':
    raise SystemExit(main())
