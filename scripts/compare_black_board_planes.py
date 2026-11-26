"""Compare black-interior, white-interior and unrestricted board profiles on common poses."""
import argparse
import shutil
from collections import Counter

import cv2
import numpy as np

from adjust_white_board_planes import (BOARD, PREVIOUS, adjust, board_metrics, gauge_comparison,
                                      rays_for, white_mapping)
from capture_cup_continuous_trial import frozen_inputs
from compare_board_sampling_and_closure import WHITE
from fit_restricted_joint_planes import LABELS, REPLAY, digest, read, save
from laser_profile_refinement import refine_stripes
from replay_board_dual_laser_check import checked
from replay_board_white_patches import white_cell_mask
from scanner_app.core import ROOT, run_id


CONTROL = ROOT / 'results/calibration/20261118_154922_f0b68573_board_sampling_closure/report.json'
POLICIES = ('black', 'white', 'all')


def search_seeds(seeds, matrix, distortion):
    # Fit in undistorted space; project only the measured longitudinal span back to the raw image.
    xy = cv2.undistortPoints(seeds[:, None, :], matrix, distortion, P=matrix).reshape(-1, 2)
    vx, vy, x, y = cv2.fitLine(xy.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    direction = np.array([vx, vy])
    along = (xy - [x, y]) @ direction
    uv = [x,y] + np.arange(np.ceil(along.min()), along.max(), 4.)[:,None]*direction
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(matrix).T
    raw, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)
    return raw.reshape(-1, 2)


def collect(role, rows, profiles, reference, crossings, matrix, distortion, hashes, selections, config):
    coverage = []
    frames = {p: [] for p in POLICIES}
    for i, row in enumerate(rows):
        if row['role'] != role:
            continue
        path = row['image_path']
        hashes[path] = row['image_sha256']
        image = cv2.imdecode(np.frombuffer(checked(path, hashes[path]), np.uint8), 0)
        mapping, parity = white_mapping(image, row, matrix, distortion)
        board = np.array(row['board_plane_camera'])
        board *= np.sign(board[2]) / np.linalg.norm(board[:3])
        record = dict(index=i, channels={})
        rays = {p: [] for p in POLICIES}
        for label, other in zip(LABELS, reversed(LABELS)):
            key = f'frame_{i:02d}_{label}_'
            seeds = profiles[key+'old_pixels']
            opposite = profiles[f'frame_{i:02d}_{other}_old_pixels']
            pixels = profiles[key+'new_pixels']
            accepted = profiles[key+'accepted']
            reasons = None
            if config is not None:
                seeds = search_seeds(seeds, matrix, distortion)
                coords = mapping(seeds)
                inside = ((coords >= 0) & (coords < [10,7])).all(axis=1)
                vx, vy, x, y = cv2.fitLine(opposite.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
                seeds = seeds[inside & (np.abs((seeds-[x,y]) @ [-vy,vx]) > 25)]
                result = refine_stripes(image, {label:seeds}, config)[label]
                pixels, accepted, reasons = result['pixels'], result['accepted'], result['profiles']
                selections[f'{i:02d}_{label}_search_seeds'] = seeds
                selections[f'{i:02d}_{label}_fitted_centers'] = pixels
            full = pixels[accepted]
            line_ok = len(full) >= 30 and np.linalg.norm(np.ptp(full, axis=0)) >= 80
            white = white_cell_mask(seeds, opposite, mapping, parity)
            black = white_cell_mask(seeds, opposite, mapping, 1-parity)
            assert not np.any(white & black)
            if config is None:
                np.testing.assert_array_equal(np.flatnonzero(white & accepted), reference[f'{i:02d}_{label}_seed_indices'])
            by_policy = {}
            for p, mask in [('black', black), ('white', white), ('all', np.ones_like(accepted))]:
                ids = np.flatnonzero(mask & accepted)
                xy = pixels[ids]
                cells = len(np.unique(np.floor(mapping(xy)), axis=0)) if len(xy) else 0
                usable = bool(line_ok and (p == 'all' or cells >= 2))
                by_policy[p] = dict(proposed=int(mask.sum()), accepted=len(ids), cells=cells, usable=usable)
                if reasons is not None:
                    by_policy[p]['rejection_flags'] = dict(Counter(reason for k in np.flatnonzero(mask)
                                                                  for reason in reasons[k]['reasons']))
                rays[p].append(rays_for(xy, matrix, distortion) if usable else None)
                selections[f'{i:02d}_{label}_{p}'] = ids
            record['channels'][label] = by_policy
        coverage.append(record)
        for p in POLICIES:
            frames[p].append(dict(index=i, board=board, rays=rays[p], cross=crossings.get(i),
                                  counts=[len(r) if r is not None else 0 for r in rays[p]]))
    return frames, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-originals', action='store_true')
    parser.add_argument('--two-pose-diagnostic', action='store_true',
                        help='Permit a rank-checked diagnostic fit from two poses, never an accepted calibration.')
    args = parser.parse_args()
    sampled = args.sample_originals
    min_poses = 2 if args.two_pose_diagnostic else 3
    inputs = frozen_inputs()
    old = read(inputs['laser']['path'])
    original = np.array([old['result'][label]['laser_plane']['coefficients'] for label in LABELS])
    intr = read(inputs['intrinsics']['path'])
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    ctrl = read(CONTROL)
    hashes = {str(CONTROL): digest(CONTROL)}
    for path in (PREVIOUS, REPLAY/'profile_points.npz', REPLAY/'report.json', WHITE/'board_profiles.npz'):
        hashes[str(path)] = ctrl['hashes_verified'][str(path)]
        checked(path, hashes[str(path)])
    profiles = np.load(REPLAY/'profile_points.npz')
    reference = np.load(WHITE/'board_profiles.npz')
    crossings = {c['frame']:c['ray'] for c in read(REPLAY/'report.json')['calibration_crossings']}
    config = read(BOARD)['profile_config'] if sampled else None
    if sampled:
        hashes[str(BOARD)] = digest(BOARD)
    suffix = '_black_board_raw_search' if sampled else '_black_board_planes'
    if args.two_pose_diagnostic:
        suffix += '_sparse_diagnostic'
    out = ROOT/'results/calibration'/(run_id() + suffix)
    out.mkdir()
    shutil.copyfile(__file__, out/'source_compare_black_board_planes.py')
    save(out/'protocol.json', dict(inputs=inputs, objective='Same fixed six plane parameters, equal pose weights and signed board-normal least squares as previous white-only candidate. No cross term or object constraint.',
         support='Both colors use identical proposals and profile gates. Original raw images identify per-frame black/white parity. Both interior masks require full 30x30 px patch in one internal cell and >25 px from opposite stripe. Require same historical whole-line coverage and >=2 cells. No threshold changes.',
         sampling=('4 px spacing in undistorted image along fitted observed stripe span, inside board and >25 px from other line. Fit raw profiles with unchanged Gaussian gates. Only accepted measured centers enter calibration. Held-out crossing rays fixed from archived full-stripe fits.' if sampled else 'Archived seeds and accepted centers.'),
         selection='Lock models before evaluating original five heldout poses or gauge. Primary comparisons use common training poses per laser. Also fit native black if coverage differs. Require full rank.',
         minimum_training_poses_per_channel=min_poses, sparse_diagnostic=args.two_pose_diagnostic))
    selections = {}
    train, coverage = collect('fit', old['stripe_checks'], profiles, reference, crossings, matrix, distortion, hashes, selections, config)
    common = [[f['index'] for n,f in enumerate(train['black'])
               if all(train[p][n]['rays'][j] is not None for p in POLICIES)] for j in (0, 1)]
    models = {'original': original}
    diagnostics = {}
    for name in (*POLICIES, 'black_native'):
        policy = 'black' if name == 'black_native' else name
        training = []
        for f in train[policy]:
            rays = [r if name == 'black_native' or f['index'] in common[j] else None for j, r in enumerate(f['rays'])]
            training.append(dict(f, rays=rays))
        ids = [[f['index'] for f in training if f['rays'][j] is not None] for j in (0,1)]
        if name == 'black_native' and ids == common:
            continue
        entry = dict(poses=ids, points=[sum(len(f['rays'][j]) for f in training if f['rays'][j] is not None) for j in (0,1)])
        diagnostics[name] = entry
        if min(map(len, ids)) < min_poses:
            entry['status'] = 'insufficient training poses'
            continue
        models[name], entry['fit'] = adjust(training, original)
    candidate = out/'candidate_planes.json'
    save(candidate, dict(status='offline_only', units='mm', frame='OpenCV camera', order=LABELS,
                         planes={k:v.tolist() for k,v in models.items()}, diagnostics=diagnostics,
                         protocol_sha256=digest(out/'protocol.json')))
    hashes[str(candidate)] = digest(candidate)
    held, hold_coverage = collect('holdout', old['stripe_checks'], profiles, reference, crossings, matrix, distortion, hashes, selections, config)
    boards = {}
    for policy, frames in held.items():
        if all(any(f['rays'][j] is not None for f in frames) for j in (0,1)):
            boards[policy] = {name:board_metrics(frames, model) for name,model in models.items()}
    gauge = gauge_comparison(out, inputs, models, matrix, distortion, read(PREVIOUS), hashes)
    for policy in ('white', 'all'):
        native = [[f['index'] for f in train[policy] if f['rays'][j] is not None] for j in (0,1)]
        if not sampled and native == common and policy in models:
            for key in ('separation_mm','angle_deg','crossing_rms_mm'):
                np.testing.assert_allclose(gauge[policy][key], ctrl['gauge'][policy+'_separate'][key], rtol=0, atol=1e-6)
    np.savez_compressed(out/'seed_indices.npz', **selections)
    for path, expected in hashes.items():
        checked(path, expected)
    assert inputs == frozen_inputs()
    save(out/'report.json', dict(train_coverage=coverage, heldout_coverage=hold_coverage, training=diagnostics,
         common_training_poses=common, boards=boards, gauge=gauge, frozen_hashes=hashes,
         limits='Historical evaluation on one gauge face. The two colors sample different spatial positions. No absolute size or XYZ reference.'))
    print(out)
    for k,v in diagnostics.items():
        print(k, v['points'], list(map(len,v['poses'])), gauge.get(k))
    print('Held-out board all-profile RMS and camera-ray Z closure:')
    for k,v in boards['all'].items():
        print(k, v['board_rms_pose_balanced_mm'], v['crossing_rms_mm'])


if __name__ == '__main__':
    main()
