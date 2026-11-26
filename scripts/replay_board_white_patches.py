"""Evaluate frozen dual-laser geometry on matched interior white-board profiles."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from capture_cup_continuous_trial import frozen_inputs
from diagnose_cup_gauge_consistency import stats
from laser_profile_refinement import refine_stripes
from replay_board_dual_laser_check import board_residual, checked, digest
from scanner_app.core import ROOT, detect_board, run_id, utc_now


def undistort(pixels, matrix, distortion):
    return cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), matrix,
                              distortion, P=matrix).reshape(-1, 2)


def transform(pixels, homography):
    return cv2.perspectiveTransform(np.asarray(pixels, float).reshape(-1, 1, 2),
                                    homography).reshape(-1, 2)


def white_cell_mask(seeds, other, map_to_board, white_parity):
    span = 15.0
    offsets = np.array([[-span, -span], [-span, span], [span, -span], [span, span]])
    patch = map_to_board((seeds[:, None, :] + offsets).reshape(-1, 2)).reshape(-1, 4, 2)
    cells = np.floor(patch).astype(int)
    cell = cells[:, 0]
    same = (cells == cell[:, None, :]).all(axis=(1, 2))
    inside = ((cell >= 0) & (cell < [10, 7])).all(axis=1)
    vx, vy, px, py = cv2.fitLine(other.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    gap = np.abs((seeds - [px, py]) @ np.array([-vy, vx]))
    return same & inside & (cell.sum(axis=1) % 2 == white_parity) & (gap > 25.0)


def main():
    inputs = frozen_inputs()
    replay = ROOT / 'results/calibration/20261118_145706_d971335d_board_dual_laser_check/report.json'
    replay_bytes = replay.read_bytes()
    archived = json.loads(replay_bytes)
    if archived['inputs'] != inputs or len(archived['stations']) != 5:
        raise ValueError('Unexpected source calibration or held-out pose count')
    intr = json.loads(checked(inputs['intrinsics']['path'], inputs['intrinsics']['sha256']))
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    original = Path(inputs['laser']['path'])
    calibration = json.loads(checked(original, inputs['laser']['sha256']))
    seeds_file = original.with_name('laser_points.npz')
    source_hashes = archived['input_sha256']
    checked(seeds_file, source_hashes[str(seeds_file)])
    seeds_file_data = np.load(seeds_file, allow_pickle=False)
    config = archived['profile_config']
    channels = ('image_slope_positive', 'image_slope_negative')
    planes = {channel: np.array(calibration['result'][channel]['laser_plane']['coefficients'])
              for channel in channels}
    board_grid = np.mgrid[0:11, 0:8].T.reshape(-1, 2).astype(float)
    cell_centers = np.mgrid[0:10, 0:7].T.reshape(-1, 2) + .5
    cell_parity = np.floor(cell_centers).astype(int).sum(axis=1) % 2
    station_rows = []
    details = {}
    used = {str(replay): digest(replay_bytes), str(seeds_file): source_hashes[str(seeds_file)]}
    for station in archived['stations']:
        index = station['index']
        row = next(item for item in calibration['stripe_checks'] if item.get('image_path') == station['images'][0])
        if row['role'] != 'holdout':
            raise ValueError('Source role changed')
        frames, corner_rows = [], []
        for image_path in map(Path, station['images']):
            meta_path = image_path.with_suffix('.json')
            image = cv2.imdecode(np.frombuffer(checked(image_path, source_hashes[str(image_path)]), np.uint8), 0)
            meta = json.loads(checked(meta_path, source_hashes[str(meta_path)]))
            if (image is None or list(image.shape[::-1]) != intr['image_size']
                    or meta['acquisition_window'] != row['acquisition_window']
                    or meta['settings_readback']['ExposureTime'] != 8000
                    or meta['laser_state'] != 'both_on_operator_confirmed'):
                raise ValueError(f'Not a matching 8 ms board frame: {image_path}')
            found = detect_board(image, 11, 8)
            if not found['found']:
                raise ValueError(f'Repeat board corners not detected: {image_path}')
            frames.append(image)
            corner_rows.append(np.array(found['corners'], float))
            for path in (image_path, meta_path):
                used[str(path)] = source_hashes[str(path)]

        safe = np.ones(88, bool)
        safe[row['pose_corners_excluded']] = False
        first, *rest = corner_rows
        for corners in rest:
            if np.mean(np.sum((corners-first)**2, axis=1)) > np.mean(np.sum((corners[::-1]-first)**2, axis=1)):
                corners[:] = corners[::-1].copy()
        stable = np.linalg.norm(np.asarray(rest)[:, safe] - first[safe], axis=2)
        undistorted_corners = undistort(first, matrix, distortion)
        homography, _ = cv2.findHomography(undistorted_corners[safe], board_grid[safe], 0)
        center_uv = transform(cell_centers, np.linalg.inv(homography))
        rays = np.c_[center_uv, np.ones(len(center_uv))] @ np.linalg.inv(matrix).T
        projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)
        centers = np.rint(projected.reshape(-1, 2)).astype(int)
        image = frames[0]
        levels = np.array([np.median(image[y-4:y+5, x-4:x+5]) for x, y in centers])
        parity_levels = [float(np.median(levels[cell_parity == value])) for value in (0, 1)]
        if abs(parity_levels[0] - parity_levels[1]) < 10:
            raise ValueError('White checker squares not identifiable')
        white_parity = int(np.argmax(parity_levels))
        seeds = {channel: seeds_file_data[f'frame_{index:02d}_{channel}_pixels'] for channel in channels}

        def map_to_board(pixels):
            return transform(undistort(pixels, matrix, distortion), homography)

        refined = [refine_stripes(frame, seeds, config) for frame in frames]
        result = {'index': index, 'images': station['images'], 'white_parity': white_parity,
                  'parity_dn_medians': parity_levels, 'corner_motion_px': stats(stable.ravel()), 'channels': {}}
        for channel, other in (channels, channels[::-1]):
            white = white_cell_mask(seeds[channel], seeds[other], map_to_board, white_parity)
            accepted = white & np.logical_and.reduce([frame[channel]['accepted'] for frame in refined])
            record = {'white_patch_proposals': int(white.sum()), 'common_accepted': int(accepted.sum())}
            result['channels'][channel] = record
            if not np.any(accepted):
                continue
            pixels = np.array([frame[channel]['pixels'][accepted] for frame in refined])
            offsets = np.array([[p['offset_px'] for p in frame[channel]['profiles']]
                                for frame in refined])[:, accepted]
            board = np.array(station['reference_plane_camera'])
            residual = np.array([board_residual(frame, matrix, distortion, planes[channel], board)
                                 for frame in pixels])
            record.update(normal_repeatability_px=stats((offsets-offsets.mean(axis=0)).ravel()),
                          signed_center_change_first_to_last_px=stats(offsets[-1]-offsets[0]),
                          normal_board_error_mm=stats(residual.mean(axis=0)),
                          frame_mean_board_error_mm=residual.mean(axis=1).tolist(),
                          normal_board_repeatability_mm=stats((residual-residual.mean(axis=0)).ravel()))
            details.update({f's{index}_{channel}_pixels': pixels,
                            f's{index}_{channel}_origin_index': np.flatnonzero(accepted),
                            f's{index}_{channel}_board_residual_mm': residual})
        station_rows.append(result)
        print(f'white-patch holdout {index}: {[result["channels"][key]["common_accepted"] for key in channels]}', flush=True)

    for path, expected in used.items():
        checked(path, expected)
    if frozen_inputs() != inputs:
        raise RuntimeError('Frozen inputs changed')
    output = ROOT / 'results/calibration' / (run_id() + '_board_white_patch_replay')
    output.mkdir()
    shutil.copyfile(__file__, output / 'source_replay_board_white_patches.py')
    np.savez_compressed(output / 'matched_profiles.npz', **details)
    report = {'created_utc': utc_now(), 'inputs': inputs, 'input_sha256': used,
              'stations': station_rows, 'exposure_us': 8000, 'frames': sum(len(s['images']) for s in station_rows),
              'method': 'Archived plane per station; fixed seeds across three repeats, 30 px square wholly in the same white checker cell, >25 px from opposite stripe fit; require valid profile in all repeats.',
              'limits': ['No exposure contrast, new images, or independent length reference.',
                         'Channel residuals use different positions and share the camera-based board plane.',
                         'White-cell mask is geometric; it does not certify local flatness or material uniformity.']}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
