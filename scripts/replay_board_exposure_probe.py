"""Historical 8/20/30 ms board probe: compare matched white-cell profiles."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from capture_cup_continuous_trial import frozen_inputs
from diagnose_cup_gauge_consistency import stats
from laser_profile_refinement import DEFAULTS, refine_stripes
from replay_board_dual_laser_check import checked, digest
from replay_board_white_patches import transform, undistort, white_cell_mask
from scanner_app.core import ROOT, detect_board, run_id, utc_now
from solve_turntable_calibration import cross_stripes, laser_free_corners


def main():
    inputs = frozen_inputs()
    source = ROOT / 'results/camera/20261114_161019_9be80b41_exposure_probe/report.json'
    payload = source.read_bytes()
    probe = json.loads(payload)
    exposures = [row['actual_us'] for row in probe['frames']]
    if exposures != [8000., 20000., 30000.] or probe['motion_commands'] != 0 or probe['serial'] != 'DB3020797':
        raise ValueError('Unexpected source probe')
    intr = json.loads(checked(inputs['intrinsics']['path'], inputs['intrinsics']['sha256']))
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    frames = [cv2.imdecode(np.frombuffer(checked(row['path'], row['sha256']), np.uint8), 0) for row in probe['frames']]
    if any(image is None or list(image.shape[::-1]) != intr['image_size'] for image in frames):
        raise ValueError('Invalid image size')
    found = [detect_board(image, 11, 8) for image in frames]
    if not all(row['found'] for row in found):
        raise ValueError('Incomplete corner coverage')
    corners = [np.array(row['corners'], float) for row in found]
    ref = corners[0]
    seeds = cross_stripes(frames[0], ref, background_kernel=21)
    safe = laser_free_corners(ref, seeds, 12)
    shifts = []
    for observed in corners:
        if np.mean(np.sum((observed-ref)**2, axis=1)) > np.mean(np.sum((observed[::-1]-ref)**2, axis=1)):
            observed = observed[::-1]
        shifts.append(stats(np.linalg.norm(observed[safe]-ref[safe], axis=1)))
    board = np.mgrid[0:11, 0:8].T.reshape(-1, 2).astype(float)
    mapping, _ = cv2.findHomography(undistort(ref, matrix, distortion)[safe], board[safe], 0)
    cell_centers = np.mgrid[0:10, 0:7].T.reshape(-1, 2) + .5
    parity = np.floor(cell_centers).astype(int).sum(axis=1) % 2
    projected = transform(cell_centers, np.linalg.inv(mapping))
    rays = np.c_[projected, np.ones(len(projected))] @ np.linalg.inv(matrix).T
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)
    centers = np.rint(projected.reshape(-1, 2)).astype(int)
    levels = np.array([np.median(frames[0][y-4:y+5, x-4:x+5]) for x, y in centers])
    brightness = [float(np.median(levels[parity == value])) for value in (0, 1)]
    if abs(brightness[0]-brightness[1]) < 10:
        raise ValueError('White checker squares not identifiable')

    def to_board(pixels):
        return transform(undistort(pixels, matrix, distortion), mapping)

    cfg = dict(DEFAULTS, accepted_sigma_bounds_px=[1.05, 5.0])
    refined = [refine_stripes(image, seeds, cfg) for image in frames]
    laser_names = list(seeds)
    channels = {}
    for channel, other in (laser_names, laser_names[::-1]):
        mask = white_cell_mask(seeds[channel], seeds[other], to_board, int(np.argmax(brightness)))
        record = {'white_patch_proposals': int(mask.sum()), 'steps': []}
        channels[channel] = record
        for exp, result in zip(exposures, refined, strict=True):
            pair = mask & result[channel]['accepted'] & refined[0][channel]['accepted']
            delta = np.array([p['offset_px'] for p in result[channel]['profiles']]) - np.array([
                p['offset_px'] for p in refined[0][channel]['profiles']])
            record['steps'].append({'exposure_us': exp, 'paired_accepted': int(pair.sum()),
                                    'saturated_profiles': sum('saturated' in p['reasons']
                                                              for p, keep in zip(result[channel]['profiles'], mask, strict=True) if keep),
                                    'center_shift_px': stats(delta[pair])})
    checked(source, digest(payload))
    for row in probe['frames']:
        checked(row['path'], row['sha256'])
    if frozen_inputs() != inputs:
        raise RuntimeError('Frozen inputs changed during replay')
    output = ROOT / 'results/calibration' / (run_id() + '_historical_board_exposure_probe')
    output.mkdir()
    shutil.copyfile(__file__, output / 'source_replay_board_exposure_probe.py')
    result = {'created_utc': utc_now(), 'inputs_hash_verified': inputs, 'source': str(source),
              'source_sha256': digest(payload), 'images': probe['frames'], 'exposures_us': exposures,
              'exclude_laser_corner_distance_px': 12, 'corner_shift_from_8_ms_px': shifts,
              'profile_config': cfg, 'channels': channels,
              'limits': ['One image per exposure and no return-to-baseline capture.',
                         'Comparison uses accepted common white-cell profiles; saturated or invalid profiles are not extrapolated.',
                         'Historical probe, before the current light-plane fit; image-coordinate diagnostic only.']}
    (output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
