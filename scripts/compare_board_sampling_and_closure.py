"""Frozen historical 2x2 comparison of board profile selection and cross-line closure."""
import shutil
from pathlib import Path

import numpy as np

from adjust_white_board_planes import PREVIOUS, adjust, board_metrics, gauge_comparison, rays_for
from capture_cup_continuous_trial import frozen_inputs
from fit_restricted_joint_planes import LABELS, REPLAY, digest, read, save
from replay_board_dual_laser_check import checked
from scanner_app.core import ROOT, run_id


WHITE = ROOT / 'results/calibration/20261118_153917_dd925177_white_board_adjustment'


def main():
    inputs = frozen_inputs()
    prior = read(PREVIOUS)
    source = read(WHITE/'report.json')
    if source['frozen_calibration'] != inputs:
        raise ValueError('Different geometry')
    hashes = {str(p): digest(p) for p in (WHITE/'board_profiles.npz', WHITE/'report.json', PREVIOUS)}
    for p in (REPLAY/'report.json', REPLAY/'profile_points.npz'):
        hashes[str(p)] = prior['source_hashes_unchanged'][str(p)]
        checked(p, hashes[str(p)])
    old = read(inputs['laser']['path'])
    original = np.array([old['result'][k]['laser_plane']['coefficients'] for k in LABELS])
    intr = read(inputs['intrinsics']['path'])
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    pixels = np.load(REPLAY/'profile_points.npz')
    white = np.load(WHITE/'board_profiles.npz')
    cross = {r['frame']: r['ray'] for r in read(REPLAY/'report.json')['calibration_crossings']}
    out = ROOT/'results/calibration'/(run_id() + '_board_sampling_closure')
    out.mkdir()
    for filename in ('compare_board_sampling_and_closure.py', 'adjust_white_board_planes.py'):
        shutil.copyfile(ROOT/'scripts'/filename, out/filename)
    save(out/'protocol.json', dict(inputs=inputs,
         factors=['all accepted vs archived white-interior profile policy', 'without vs with same-ray Z closure'],
         geometry='Only six light-plane parameters. Same original initialization, equal weight per pose per channel, board-normal least squares. One additional mean squared Z closure term in mm for enabled arms, fixed weight 1; no sweep.',
         support='Same 17/15 fit poses, identical extracted pixels by seed ID, same 14 fit crossing rays for enabled arms; five held-out poses with fixed white and all-point supports and same fitted crossing rays. Same gauge data and ROI.',
         extra_control='Old center locations on the same refined quality mask and poses, all accepted, no closure. Checks center localization conditional on the selected support.',
         selection='Historical data previously seen. Freeze all candidates before evaluation. No object tuning.'))

    def frames(role, policy):
        frames_out = []
        for record in source['board']['original'][role]['poses']:
            i = record['index']
            row = old['stripe_checks'][i]
            assert row['role'] == role
            hashes[row['image_path']] = row['image_sha256']
            board = np.asarray(row['board_plane_camera'])
            board = board*np.sign(board[2])/np.linalg.norm(board[:3])
            rays = []
            for j, label in enumerate(LABELS):
                key = f'{i:02d}_{label}'
                full = pixels['frame_'+key+'_new_pixels']
                mask = pixels['frame_'+key+'_accepted']
                indices = white[key+'_seed_indices']
                assert mask[indices].all() and int(mask.sum()) == record['coverage'][j]['accepted']
                np.testing.assert_allclose(full[indices], white[key+'_pixels'], atol=1e-7, rtol=0)
                if not record['coverage'][j]['usable']:
                    rays.append(None)
                    continue
                if policy == 'white':
                    selected = full[indices]
                elif policy == 'old_center':
                    selected = pixels['frame_'+key+'_old_pixels'][mask]
                else:
                    selected = full[mask]
                rays.append(rays_for(selected, matrix, distortion))
            frames_out.append(dict(index=i, board=board, cross=cross.get(i), rays=rays,
                                   counts=[len(r) if r is not None else 0 for r in rays]))
        return frames_out

    models = {'original': original}
    diagnostics = {}
    for policy in ('all', 'white', 'old_center'):
        train = frames('fit', policy)
        rays = [f['cross'] for f in train if f['cross'] is not None and all(r is not None for r in f['rays'])]
        assert len(rays) == 14
        for use_closure in ([False] if policy == 'old_center' else [False, True]):
            name = policy + ('_closure' if use_closure else '_separate')
            models[name], diagnostics[name] = adjust(train, original, rays if use_closure else None)
            diagnostics[name]['training_points'] = np.sum([f['counts'] for f in train],axis=0).tolist()
    expected = read(WHITE/'candidate_planes.json')['planes']
    np.testing.assert_allclose(models['white_separate'], [expected[k] for k in LABELS], atol=2e-6, rtol=0)
    candidate = out/'offline_models.json'
    save(candidate, dict(planes={k:v.tolist() for k,v in models.items()}, order=LABELS, fit=diagnostics,
                         status='diagnostic_only', protocol_sha256=digest(out/'protocol.json')))
    hashes[str(candidate)] = digest(candidate)
    board = {}
    for policy in ('white','all'):
        held = frames('holdout', policy)
        board[policy] = {name: board_metrics(held, planes) for name, planes in models.items()}
    gauge = gauge_comparison(out, inputs, models, matrix, distortion, prior, hashes)
    for key in ('separation_mm','crossing_rms_mm','angle_deg'):
        np.testing.assert_allclose(gauge['white_separate'][key], source['gauge']['white_board'][key], atol=1e-6, rtol=0)
    for path, expected_hash in hashes.items():
        checked(path, expected_hash)
    assert frozen_inputs() == inputs
    save(out/'report.json', dict(gauge=gauge, heldout_board=board, hashes_verified=hashes,
         limits='One historical gauge face, historical board holdout, fixed closure weight; white-interior mask also changes spatial coverage. No absolute XYZ or independent scale.'))
    print(out)
    for name, result in gauge.items():
        summary = board['white'][name]
        print(name, result['separation_mm'], result['crossing_rms_mm'], result['angle_deg'],
              summary['crossing_rms_mm'], summary['board_rms_pose_balanced_mm'])


if __name__ == '__main__':
    main()
