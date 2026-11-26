"""Measure relative output angle from a planar target on the turntable.

Use a fixed camera and original Mono8 PNG frames with capture sidecars. The
first square defines the plane and the zero angle. A second stationary marker
in the same plane can reject camera movement. Positive angle is clockwise in
the rectified image. No drive control or gear ratio is used.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scanner_app.core import detect_board


SQUARE = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def rectify(points, homography):
    return cv2.perspectiveTransform(points.reshape(1, 4, 2), homography)[0]


def marker_pose(points, homography):
    square = rectify(points, homography)
    first = square[1] - square[0]
    opposite = square[2] - square[3]
    side_lengths = np.linalg.norm(np.roll(square, -1, axis=0) - square, axis=1)
    if not np.allclose(side_lengths, 1, atol=.08):
        raise ValueError('Moving marker is inconsistent with the reference plane or is too distorted')
    return float(np.arctan2(*(first + opposite)[::-1]))


def checkerboard_pose(pixels, object_points, matrix, distortion):
    """Return the best IPPE fit and flag a competing plane orientation."""
    observed = np.ascontiguousarray(pixels.reshape(-1, 2), dtype=np.float64)
    count, rotations, translations, _ = cv2.solvePnPGeneric(
        object_points, observed, matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    poses = []
    for rvec, tvec in zip(rotations, translations):
        rotation = cv2.Rodrigues(rvec)[0]
        if np.any((object_points @ rotation.T + tvec.ravel())[:, 2] <= 0):
            continue
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
        residual = projected.reshape(-1, 2) - observed
        rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if np.isfinite(rms):
            poses.append((rms, rotation, tvec.ravel()))
    if not count or not poses:
        raise ValueError('No finite checkerboard pose in front of the camera')
    poses.sort(key=lambda pose: pose[0])
    rms, rotation, translation = poses[0]
    ambiguous = False
    if len(poses) > 1:
        second_rms, second_rotation, _ = poses[1]
        gap = cv2.Rodrigues(second_rotation @ rotation.T)[0]
        ambiguous = bool(second_rms - rms < .05 and np.degrees(np.linalg.norm(gap)) > .2)
    return rotation, translation, rms, ambiguous


def analyze_checkerboard(session, columns, rows, *, intrinsics=None, square_mm=None, compare=()):
    """Measure stationary corner repeatability without assuming a fixed board plane."""
    frames = [frame for directory in (session, *compare) for frame in sorted(directory.glob('frame_*.png'))]
    if len(frames) < 3:
        raise ValueError('Need at least three original checkerboard frames')
    reference = image_size = None
    reference_rotation = None
    reference_ambiguous = False
    if intrinsics is not None:
        if square_mm is None or not np.isfinite(square_mm) or square_mm <= 0:
            raise ValueError('Calibrated checkerboard poses require a positive square size')
        grid = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
        object_points = np.column_stack((grid * square_mm, np.zeros(len(grid))))
        matrix = np.asarray(intrinsics['camera_matrix'], dtype=float)
        distortion = np.asarray(intrinsics['distortion'], dtype=float)
        if (not intrinsics['serial'] or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.isfinite(distortion).all() or min(matrix[0, 0], matrix[1, 1]) <= 0):
            raise ValueError('Invalid or unidentified camera calibration')
    observations = []
    for frame in frames:
        image = cv2.imdecode(np.fromfile(frame, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Could not read original frame: {frame.name}')
        board = detect_board(image, columns, rows)
        if not board['found']:
            raise ValueError(f'Full checkerboard missing in {frame.name}')
        pixels = np.asarray(board['corners'], dtype=np.float64).reshape(rows, columns, 2)
        if reference is None:
            reference = pixels
            image_size = board['image_size']
        if board['image_size'] != image_size:
            raise ValueError('Checkerboard image size changed')
        orderings = (pixels, pixels[::-1, ::-1])
        if rows == columns:
            orderings += (np.rot90(pixels), np.rot90(pixels, 3))
        ordered = min(orderings, key=lambda ordering: np.mean((ordering - reference) ** 2))
        displacement = np.linalg.norm(ordered - reference, axis=2)
        row = {'file': frame.name, 'rms_corner_shift_px': float(np.sqrt(np.mean(displacement ** 2))),
               'max_corner_shift_px': float(np.max(displacement)), 'coverage_pct': board['coverage_pct']}
        if intrinsics is not None:
            metadata = json.loads(frame.with_suffix('.json').read_text(encoding='utf-8'))
            if (board['image_size'] != intrinsics['image_size'] or metadata['camera']['serial'] != intrinsics['serial']
                    or metadata['image_sha256'] != hashlib.sha256(frame.read_bytes()).hexdigest()):
                raise ValueError(f'Camera, image size or capture hash mismatch in {frame}')
            rotation, translation, rms, ambiguous = checkerboard_pose(ordered, object_points, matrix, distortion)
            if reference_rotation is None:
                reference_rotation = rotation
                reference_ambiguous = ambiguous
            relative = cv2.Rodrigues(rotation @ reference_rotation.T)[0].ravel()
            row.update(path=str(frame.resolve()), board_to_camera_rotation=rotation.tolist(),
                       board_origin_in_camera_mm=translation.tolist(), pose_rms_px=rms,
                       pose_ambiguous=ambiguous,
                       relative_rotation_vector_deg=None if ambiguous or reference_ambiguous else np.degrees(relative).tolist())
        observations.append(row)
    result = {'status': 'complete', 'method': 'checkerboard corner repeatability relative to the first frame',
              'limitations': 'Image-space measurements only. Board angle requires a calibrated camera model.',
              'board': {'inner_columns': columns, 'inner_rows': rows}, 'image_size': image_size,
              'frames': observations}
    if intrinsics is not None:
        result.update(method='calibrated planar IPPE poses in camera coordinates',
                      limitations='Requires an unchanged camera and rigid board mounting. Corner symmetry is resolved '
                                  'against the first pose; use nearby viewpoints with the same face visible. '
                                  'No rotation is reported when competing planar poses are ambiguous.')
        result['board']['square_mm'] = square_mm
    return result


def analyze(session, marker_id, fixed_id=None):
    options = cv2.aruco.DetectorParameters()
    options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), options)
    frames = sorted(session.glob('frame_*.png'))
    if len(frames) < 3 or marker_id == fixed_id:
        raise ValueError('Need at least three frames and distinct moving/fixed marker IDs')
    result = {'status': 'complete', 'marker_id': marker_id, 'fixed_id': fixed_id, 'frames': []}
    homography = fixed_reference = None
    started = None
    clock = None
    for frame in frames:
        metadata = json.loads(frame.with_suffix('.json').read_text(encoding='utf-8'))
        frame_clock = 'monotonic_ns' if 'trigger_monotonic_ns' in metadata else 'utc'
        if clock is None:
            clock = frame_clock
        if frame_clock != clock:
            raise ValueError('Frame timestamps use mixed clock sources')
        timestamp = (metadata['trigger_monotonic_ns'] if clock == 'monotonic_ns'
                     else datetime.fromisoformat(metadata['trigger_sent_utc']))
        image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Could not read original frame: {frame.name}')
        corners, ids, _ = detector.detectMarkers(image)
        markers = {} if ids is None else {int(i): c[0] for i, c in zip(ids.ravel(), corners)}
        if len(markers) != len(corners):
            raise ValueError(f'Duplicate marker ID in {frame.name}')
        if marker_id not in markers or (fixed_id is not None and fixed_id not in markers):
            raise ValueError(f'Required marker missing in {frame.name}')
        moving = markers[marker_id]
        if min(np.linalg.norm(np.roll(moving, -1, axis=0) - moving, axis=1)) < 25:
            raise ValueError(f'Marker is too small to track reliably in {frame.name}')
        if homography is None:
            started = timestamp
            homography = cv2.getPerspectiveTransform(moving.astype(np.float32), SQUARE)
            if fixed_id is not None:
                fixed_reference = markers[fixed_id]
        if fixed_reference is not None and np.max(np.linalg.norm(markers[fixed_id] - fixed_reference, axis=1)) > 1.5:
            raise ValueError(f'Stationary marker shifted by more than 1.5 pixels in {frame.name}')
        elapsed = (timestamp - started) / 1e9 if clock == 'monotonic_ns' else (timestamp - started).total_seconds()
        if result['frames'] and elapsed <= result['frames'][-1]['elapsed_s']:
            raise ValueError('Frame trigger times must increase')
        row = {'file': frame.name, 'elapsed_s': elapsed, 'marker_angle_rad': marker_pose(moving, homography)}
        if clock == 'monotonic_ns':
            row['trigger_monotonic_ns'] = timestamp
        result['frames'].append(row)
    angles = np.unwrap([frame.pop('marker_angle_rad') for frame in result['frames']])
    times = [frame['elapsed_s'] for frame in result['frames']]
    for index, frame in enumerate(result['frames']):
        frame['relative_angle_deg'] = float(np.degrees(angles[index] - angles[0]))
        if index:
            interval = frame['elapsed_s'] - result['frames'][index - 1]['elapsed_s']
            frame['mean_table_rpm_since_previous'] = float((angles[index] - angles[index - 1]) / interval * 60 / (2 * np.pi))
        previous = int(np.searchsorted(times, frame['elapsed_s'] - 1, side='right')) - 1
        if previous >= 0:
            interval = frame['elapsed_s'] - times[previous]
            frame['window_s'] = interval
            frame['mean_table_rpm_over_window'] = float((angles[index] - angles[previous]) / interval * 60 / (2 * np.pi))
    result['timing_source'] = f'Host software trigger timestamps ({clock}), not exact exposure timestamps'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--marker-id', type=int, default=0)
    parser.add_argument('--fixed-id', type=int)
    parser.add_argument('--checkerboard', nargs=2, type=int, metavar=('COLS', 'ROWS'),
                        help='Measure stationary checkerboard corner repeatability or calibrated poses')
    parser.add_argument('--intrinsics', type=Path)
    parser.add_argument('--square-mm', type=float)
    parser.add_argument('--compare', nargs='+', type=Path, default=(), help='Additional stationary pose sessions')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if (args.intrinsics or args.compare or args.square_mm is not None) and not args.checkerboard:
        parser.error('--intrinsics, --square-mm and --compare require --checkerboard')
    try:
        intrinsics = json.loads(args.intrinsics.read_text(encoding='utf-8')) if args.intrinsics else None
        report = (analyze_checkerboard(args.session, *args.checkerboard, intrinsics=intrinsics,
                                      square_mm=args.square_mm, compare=args.compare) if args.checkerboard
                  else analyze(args.session, args.marker_id, args.fixed_id))
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        report = {'status': 'failed', 'error': str(exc)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(args.report.resolve())
    return int(report['status'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())
