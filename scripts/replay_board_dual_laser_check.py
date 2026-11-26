"""Read-only replay of the five original held-out board poses and their repeats."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from capture_cup_continuous_trial import frozen_inputs
from diagnose_cup_gauge_consistency import stats
from laser_profile_refinement import DEFAULTS, refine_stripes
from replay_laser_profile_calibration import crossing_ray
from scanner_app.core import ROOT, run_id, utc_now
from scanner_app.reconstruction import intersect_camera_rays


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def checked(path, expected):
    payload = Path(path).read_bytes()
    if digest(payload) != expected:
        raise ValueError(f'Archived input hash mismatch: {path}')
    return payload


def board_residual(pixels, camera_matrix, distortion, plane, board):
    points = intersect_camera_rays(pixels, camera_matrix, distortion, plane)
    return points @ board[:3] + board[3]


def main():
    inputs = frozen_inputs()
    plane_path = Path(inputs['laser']['path'])
    source = json.loads(checked(plane_path, inputs['laser']['sha256']))
    intrinsics = json.loads(checked(inputs['intrinsics']['path'], inputs['intrinsics']['sha256']))
    camera_matrix = np.array(intrinsics['camera_matrix'])
    distortion = np.array(intrinsics['distortion'])
    previous_replay = ROOT / 'results/calibration/20261114_183104_fbbfa177_profile_replay/protocol.json'
    archived_hashes = json.loads(previous_replay.read_bytes())['frozen_original_files']
    audit_path = plane_path.with_name('audit.json')
    points_path = plane_path.with_name('laser_points.npz')
    audit = json.loads(checked(audit_path, archived_hashes[str(audit_path)]))
    checked(points_path, archived_hashes[str(points_path)])
    archived_points = np.load(points_path, allow_pickle=False)
    raw = {Path(row['path']): row['sha256'] for row in audit['all_raw_images']}
    input_records = {str(path): expected for path, expected in raw.items()}
    for item in audit['source_reports']:
        input_records[item['path']] = item['sha256']
    input_records.update({str(audit_path): archived_hashes[str(audit_path)],
                          str(points_path): archived_hashes[str(points_path)]})
    for path, expected in input_records.items():
        checked(path, expected)
    channels = ('image_slope_positive', 'image_slope_negative')
    planes = {channel: np.array(source['result'][channel]['laser_plane']['coefficients'])
              for channel in channels}
    config = dict(DEFAULTS, accepted_sigma_bounds_px=[1.05, 5.0])
    rows = [row for row in source['stripe_checks'] if 'board_plane_camera' in row and 'error' not in row]
    held = [(index, row) for index, row in enumerate(rows) if row['role'] == 'holdout']
    if len(rows) != 22 or len(held) != 5:
        raise ValueError('Unexpected original pose split')
    exposures = Counter()
    for path, expected in raw.items():
        sidecar = path.with_suffix('.json')
        payload = sidecar.read_bytes()
        metadata = json.loads(payload)
        if metadata['image_sha256'] != expected or metadata['camera']['serial'] != 'DB3020797':
            raise ValueError(f'Sidecar/image association mismatch: {sidecar}')
        input_records[str(sidecar)] = digest(payload)
        exposures[metadata['settings_readback']['ExposureTime']] += 1

    stations = []
    for index, row in held:
        path = Path(row['image_path'])
        board = np.array(row['board_plane_camera'])
        board = np.sign(board[2]) * board / np.linalg.norm(board[:3])
        stem = path.stem.rsplit('_', 1)[0]
        repeat_paths = sorted(candidate for candidate in raw
                              if candidate.parent == path.parent and candidate.stem.rsplit('_', 1)[0] == stem)
        if len(repeat_paths) != 3 or repeat_paths[0] != path or raw[path] != row['image_sha256']:
            raise ValueError(f'Unexpected audited station repeats: {path}')
        seeds = {channel: archived_points[f'frame_{index:02d}_{channel}_pixels'] for channel in channels}
        repeats = []
        for image_path in repeat_paths:
            image = cv2.imdecode(np.frombuffer(checked(image_path, raw[image_path]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or list(image.shape[::-1]) != intrinsics['image_size']:
                raise ValueError(f'Invalid calibrated image dimensions: {image_path}')
            repeats.append(refine_stripes(image, seeds, config))
        result = {'index': index, 'source_batch': path.parent.name, 'station': stem,
                  'reference_plane_camera': board.tolist(), 'optical_axis_intercept_mm': float(-board[3]/board[2]),
                  'images': [str(value) for value in repeat_paths], 'channels': {}}
        for channel in channels:
            common = np.logical_and.reduce([repeat[channel]['accepted'] for repeat in repeats])
            span = float(np.linalg.norm(np.ptp(seeds[channel][common], axis=0))) if np.any(common) else 0.0
            record = {'common_count': int(common.sum()), 'seed_count': len(common), 'span_px': span,
                      'sufficient_support': bool(common.sum() >= 30 and span >= 80)}
            result['channels'][channel] = record
            if not record['sufficient_support']:
                continue
            old = board_residual(seeds[channel][common], camera_matrix, distortion, planes[channel], board)
            new = np.array([board_residual(repeat[channel]['pixels'][common], camera_matrix,
                                           distortion, planes[channel], board) for repeat in repeats])
            per_point_mean = new.mean(axis=0)
            record.update(original_center_reference_frame_mm=stats(old),
                          refined_center_reference_frame_mm=stats(new[0]),
                          refined_center_three_frame_mean_mm=stats(per_point_mean),
                          refined_center_frame_means_mm=new.mean(axis=1).tolist(),
                          matched_point_within_station_repeatability_mm=stats((new-per_point_mean).ravel()))
        ray = crossing_ray(seeds, camera_matrix, distortion)
        if ray is not None:
            board_z = float(-board[3] / (board[:3] @ ray))
            route_z = {channel: float(-plane[3] / (plane[:3] @ ray)) for channel, plane in planes.items()}
            result['original_supported_crossing'] = {
                'board_z_mm': board_z, 'negative_minus_positive_z_mm': route_z[channels[1]] - route_z[channels[0]],
                'channel_z_minus_board_z_mm': {channel: value - board_z for channel, value in route_z.items()},
            }
        stations.append(result)
        print(f'Checked holdout {len(stations)}/5', flush=True)

    for path, expected in input_records.items():
        checked(path, expected)
    if frozen_inputs() != inputs:
        raise RuntimeError('Frozen input identities changed during replay')
    output = ROOT / 'results/calibration' / (run_id() + '_board_dual_laser_check')
    output.mkdir()
    shutil.copyfile(__file__, output / 'source_replay_board_dual_laser_check.py')
    report = {
        'created_utc': utc_now(), 'status': 'offline_replay_complete', 'inputs': inputs,
        'verified_original_raw_count': len(raw), 'input_sha256': input_records,
        'all_raw_exposure_us_counts': dict(exposures), 'exposure_sensitivity_measurable': False,
        'profile_config': config, 'stations': stations,
        'summary': {channel: stats([station['channels'][channel]['refined_center_three_frame_mean_mm']['mean']
                                    for station in stations if station['channels'][channel]['sufficient_support']])
                    for channel in channels},
        'original_crossing_z_gap_summary_mm': stats([station['original_supported_crossing']['negative_minus_positive_z_mm']
                                                     for station in stations if 'original_supported_crossing' in station]),
        'limits': ['All holdout board poses are historical and were not used to fit the original light planes.',
                   'Board pose shares camera intrinsics and relies on board flatness; it is not independent XYZ truth.',
                   'Off-crossing channel averages are taken at different board locations; their difference is not a same-point gap.',
                   'Depth, tilt and field position co-vary; no independent depth or exposure sweep.',
                   'Historical sidecars are bound by their recorded image hash and checked before/after replay; no acquisition-time sidecar hashes in the original audit.'],
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
