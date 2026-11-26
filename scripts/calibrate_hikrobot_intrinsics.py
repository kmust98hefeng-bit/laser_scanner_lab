"""Fit camera intrinsics from separate Hikrobot training and validation poses."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scanner_app.core import calibrate_intrinsics, detect_board, detect_circle_grid


def captured_records(paths, serial):
    records = []
    for path in paths:
        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if metadata['camera']['serial'] != serial or metadata['pixel_format'] != 'Mono8':
            raise ValueError(f'Unexpected camera or pixel format in {path}')
        if metadata.get('capture_window') or [metadata['width'], metadata['height']] != [2448, 2048]:
            raise ValueError(f'Expected an original full-frame 2448×2048 image in {path}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata['image_sha256']:
            raise ValueError(f'Image hash mismatch in {path}')
        records.append({'image_path': str(path.resolve()), 'image_sha256': digest,
                        'serial': serial, 'source': 'hardware'})
    return records


def require_distinct_poses(records, columns, rows, detector):
    observations = []
    for record in records:
        path = Path(record['image_path'])
        gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Could not read calibration image {path}')
        detection = detector(gray, columns, rows)
        if not detection['found']:
            raise ValueError(f'Full calibration target missing in {path}')
        points = np.asarray(detection['corners'], dtype=float).reshape(rows, columns, 2)
        orderings = (points, points[::-1, ::-1])
        if rows == columns:
            orderings += (np.rot90(points), np.rot90(points, 3))
        minimum_shift = .005 * np.hypot(*detection['image_size'])
        for prior_path, prior in observations:
            rms_shift = min(np.sqrt(np.mean(np.sum((q - prior) ** 2, axis=2))) for q in orderings)
            if rms_shift < minimum_shift:
                raise ValueError(f'Near-duplicate calibration views: {prior_path} and {path}')
        observations.append((path, points))


def score_holdout(records, result, columns, rows, pitch_mm, detector):
    grid = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    object_points = np.column_stack((grid * pitch_mm, np.zeros(len(grid)))).astype(np.float32)
    pose_points = grid.sum(axis=1) % 2 == 0
    matrix = np.asarray(result['camera_matrix'], dtype=float)
    distortion = np.asarray(result['distortion'], dtype=float)
    scores = []
    for record in records:
        path = Path(record['image_path'])
        gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Could not read validation image {path}')
        detection = detector(gray, columns, rows)
        if not detection['found'] or detection['image_size'] != result['image_size']:
            raise ValueError(f'Could not validate target or frame geometry in {path}')
        observed = np.asarray(detection['corners'], dtype=np.float32)
        ok, rvec, tvec = cv2.solvePnP(object_points[pose_points], observed[pose_points], matrix, distortion)
        if not ok:
            raise ValueError(f'Could not estimate validation board pose in {path}')
        projected, _ = cv2.projectPoints(object_points[~pose_points], rvec, tvec, matrix, distortion)
        errors = np.linalg.norm(projected.reshape(-1, 2) - observed[~pose_points], axis=1)
        scores.append({'image_path': str(path), 'image_sha256': record['image_sha256'],
                       'rms_px': float(np.sqrt(np.mean(errors ** 2))), 'max_px': float(np.max(errors))})
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--target', choices=('checkerboard', 'symmetric_circle_grid'), required=True)
    parser.add_argument('--pattern', nargs=2, type=int, metavar=('COLS', 'ROWS'), required=True)
    parser.add_argument('--pitch-mm', type=float, required=True)
    parser.add_argument('--fit', nargs='+', type=Path, required=True)
    parser.add_argument('--holdout', nargs='+', type=Path, required=True)
    args = parser.parse_args()
    if len(args.fit) < 8 or len(args.holdout) < 3:
        parser.error('Provide at least eight training poses and three separate validation poses')
    fit = captured_records(args.fit, args.serial)
    holdout = captured_records(args.holdout, args.serial)
    digests = {record['image_sha256'] for record in fit + holdout}
    if len(digests) != len(fit) + len(holdout):
        parser.error('Training and validation images must be distinct')
    columns, rows = args.pattern
    detector = detect_board if args.target == 'checkerboard' else detect_circle_grid
    require_distinct_poses(fit + holdout, columns, rows, detector)
    result = calibrate_intrinsics(fit, columns, rows, args.pitch_mm, target_type=args.target)
    scores = score_holdout(holdout, result, columns, rows, args.pitch_mm, detector)
    report = {'intrinsics_file': result['result_path'], 'training_images_used': len(result['used_images']),
              'training_rms_px': result['rms_reprojection_px'], 'holdout': scores,
              'method': 'Disjoint whole frames; one alternating half of the features estimates pose, the other half scores reprojection.'}
    path = Path(result['result_path']).with_name('holdout_validation.json')
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(path)


if __name__ == '__main__':
    main()
