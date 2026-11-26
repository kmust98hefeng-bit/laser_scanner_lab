"""Offline plane adjustment on fixed white-cell stripe profiles from original board images."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares

from capture_cup_continuous_trial import frozen_inputs
from fit_restricted_joint_planes import GAUGE, LABELS, decode, digest, gaps, read, save
from gauge_block_trial_core import reference_points
from laser_profile_refinement import refine_stripes
from reconstruct_gauge_block_trial import plane_fit
from reconstruct_gauge_profile_comparison import write_ply
from replay_board_dual_laser_check import checked
from replay_board_white_patches import transform, undistort, white_cell_mask
from replay_laser_profile_calibration import crossing_ray
from scanner_app.core import ROOT, detect_board, run_id
from scanner_app.reconstruction import intersect_camera_rays


BOARD = ROOT / 'results/calibration/20261118_145706_d971335d_board_dual_laser_check/report.json'
PREVIOUS = ROOT / 'results/calibration/20261114_193700_af84786e_restricted_joint_planes/report.json'
LAYERS = ROOT / 'results/reconstruction/20261114_182450_14901700_cloud_layers/report.json'
MASKS = ROOT / 'results/reconstruction/20261114_181442_ca3bfffe_gauge_block_diagnosis/point_diagnostics.npz'


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def rays_for(pixels, matrix, distortion):
    xy = cv2.undistortPoints(pixels.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    return np.column_stack((xy, np.ones(len(xy))))


def white_mapping(image, row, matrix, distortion):
    found = detect_board(image, 11, 8)
    if not found['found']:
        raise ValueError('Missing checkerboard corners in archived representative')
    corners = undistort(found['corners'], matrix, distortion)
    grid = np.mgrid[0:11, 0:8].T.reshape(-1, 2).astype(float)
    safe = np.ones(len(grid), bool)
    safe[row['pose_corners_excluded']] = False
    mapping, _ = cv2.findHomography(corners[safe], grid[safe], 0)
    cells = np.mgrid[0:10, 0:7].T.reshape(-1, 2)
    uv = transform(cells + .5, np.linalg.inv(mapping))
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(matrix).T
    raw, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), matrix, distortion)
    levels = [np.median(image[y-4:y+5, x-4:x+5]) for x, y in np.rint(raw.reshape(-1, 2)).astype(int)]
    parity = cells.sum(axis=1) % 2
    medians = [np.median(np.asarray(levels)[parity == i]) for i in (0, 1)]
    if abs(medians[0] - medians[1]) < 10:
        raise ValueError('Ambiguous white-square parity')
    return lambda pixels: transform(undistort(pixels, matrix, distortion), mapping), int(np.argmax(medians))


def extract(rows, role, archived, seed_data, matrix, distortion, details):
    frames = []
    for i, row in enumerate(rows):
        if row['role'] != role:
            continue
        image = cv2.imdecode(np.frombuffer(checked(row['image_path'], row['image_sha256']), np.uint8), 0)
        mapping, white = white_mapping(image, row, matrix, distortion)
        seeds = {label: seed_data[f'frame_{i:02d}_{label}_pixels'] for label in LABELS}
        refined = refine_stripes(image, seeds, archived['profile_config'])
        accepted = {k: v['pixels'][v['accepted']] for k, v in refined.items()}
        board = np.array(row['board_plane_camera'])
        board = board * np.sign(board[2]) / np.linalg.norm(board[:3])
        frame = dict(index=i, board=board, cross=crossing_ray(accepted, matrix, distortion), rays=[], counts=[])
        for label, other in zip(LABELS, reversed(LABELS)):
            mask = refined[label]['accepted'] & white_cell_mask(seeds[label], seeds[other], mapping, white)
            pix = refined[label]['pixels'][mask]
            full = accepted[label]
            coverage = len(full) >= 30 and np.linalg.norm(np.ptp(full, axis=0)) >= 80
            cells = len(np.unique(np.floor(mapping(pix)), axis=0)) if len(pix) else 0
            usable = bool(coverage and cells >= 2)
            frame['rays'].append(rays_for(pix, matrix, distortion) if usable else None)
            frame['counts'].append(dict(accepted=len(full), white=len(pix), cells=cells, usable=usable))
            key = f'{i:02d}_{label}'
            details[key + '_pixels'] = pix
            details[key + '_seed_indices'] = np.flatnonzero(mask)
        frames.append(frame)
        print(role, i, [v['white'] for v in frame['counts']], flush=True)
    return frames


def board_errors(rays, board, plane):
    z = -plane[3] / (rays @ plane[:3])
    if not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError('Invalid ray depth')
    return z * (rays @ board[:3]) + board[3]


def adjust(train, original, crossing_rays=None):
    groups = [[(f['rays'][j], f['board']) for f in train if f['rays'][j] is not None] for j in (0, 1)]
    pivots = [np.mean([(r * (-b[3] / (r @ b[:3]))[:, None]).mean(0) for r, b in group], axis=0)
              for group in groups]
    bases = [null_space(p[:3][None, :]) for p in original]

    def residual(x):
        planes = decode(x, original, pivots, bases)
        blocks = [board_errors(r, b, plane) / np.sqrt(len(group) * len(r))
                  for group, plane in zip(groups, planes) for r, b in group]
        if crossing_rays is not None:
            blocks.append(gaps(crossing_rays, planes) / np.sqrt(len(crossing_rays)))
        return np.concatenate(blocks)

    fit = least_squares(residual, np.zeros(6), method='lm', ftol=1e-12, xtol=1e-12)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or np.linalg.matrix_rank(fit.jac) != 6:
        raise ValueError('Plane adjustment failed or rank deficient')
    planes = decode(fit.x, original, pivots, bases)
    return planes, dict(pivots_mm=np.asarray(pivots).tolist(), singular_values=singular.tolist(),
                        cost_before=float(sum(residual(np.zeros(6))**2)/2), cost_after=float(fit.cost),
                        normal_change_deg=np.rad2deg(np.arccos(np.clip((planes[:,:3]*original[:,:3]).sum(1), -1, 1))).tolist(),
                        pivot_change_mm=(.1*fit.x[[2, 5]]).tolist())


def board_metrics(frames, planes):
    records = []
    for f in frames:
        channels = []
        for rays, plane in zip(f['rays'], planes):
            if rays is None:
                channels.append(None)
                continue
            errors = board_errors(rays, f['board'], plane)
            channels.append(dict(n=len(errors), mean_mm=float(errors.mean()), rms_mm=rms(errors)))
        gap = float(gaps([f['cross']], planes)[0]) if f['cross'] is not None else None
        records.append(dict(index=f['index'], channels=channels, gap_mm=gap, coverage=f['counts']))
    return dict(poses=records, board_rms_pose_balanced_mm=[
        rms([row['channels'][j]['rms_mm'] for row in records if row['channels'][j]]) for j in (0, 1)],
        crossing_rms_mm=rms([row['gap_mm'] for row in records if row['gap_mm'] is not None]))


def gauge_comparison(out, inputs, models, matrix, distortion, prior, hashes):
    def verified(path):
        path = Path(path)
        expected = prior['source_hashes_unchanged'][str(path)]
        checked(path, expected)
        hashes[str(path)] = expected
        return path

    protocol = read(verified(GAUGE / 'protocol.json'))
    source = read(verified(protocol['baseline']))
    for row in source['frames']:
        checked(row['image'], row['image_sha256'])
        hashes[row['image']] = row['image_sha256']
    verified(GAUGE / 'front_face_refined.ply')
    data = np.load(verified(GAUGE / 'points.npz'))
    station, laser = data['station_id'], data['laser_id']
    blank = ~np.load(verified(MASKS))['text_mask'][data['original_point_id']]
    checks = read(verified(LAYERS))['same_image_crossing_depth_checks']
    rays = [np.r_[c['normalized_intersection'], 1.] for c in checks if c['inside_both_measured_line_spans']]
    center, basis, _ = plane_fit(data['xyz_reference_mm'])
    normal = basis[-1]
    axis = read(inputs['axis']['path'])
    result = {}
    for name, planes in models.items():
        xyz = np.empty_like(data['xyz_reference_mm'])
        ripple = []
        for i in np.unique(station):
            angle = np.deg2rad(source['frames'][i]['encoder_predicted_angle_deg'])
            for j in (0, 1):
                mask = (station == i) & (laser == j)
                camera = intersect_camera_rays(data['pixels'][mask], matrix, distortion, planes[j])
                xyz[mask] = reference_points(camera, np.array(axis['axis_camera']), np.array(axis['point_camera_mm']), angle)
                q = xyz[mask & blank]
                local, axes, _ = plane_fit(q)
                design = np.column_stack((np.ones(len(q)), (q-local) @ axes[0]))
                heights = (q-center) @ normal
                ripple.extend(heights - design @ np.linalg.lstsq(design, heights, rcond=None)[0])
        fits = [plane_fit(xyz[blank & (laser == j)])[2] for j in (0, 1)]
        normals = np.array([f['normal'] for f in fits])
        h = -(normals @ center + [f['offset'] for f in fits]) / (normals @ normal)
        result[name] = dict(n=len(xyz), blank=int(blank.sum()), number_of_rays=len(rays),
                            separation_mm=float(abs(h[1]-h[0])), angle_deg=float(np.rad2deg(np.arccos(np.clip(abs(normals[0]@normals[1]),0,1)))),
                            crossing_rms_mm=rms(gaps(rays, planes)), fixed_reference_rms_mm=rms((xyz-center)@normal),
                            detrended_ripple_rms_mm=rms(ripple))
        if name == 'original':
            np.testing.assert_allclose(xyz, data['xyz_reference_mm'], atol=1e-8, rtol=0)
            np.testing.assert_allclose(result[name]['separation_mm'], prior['gauge'][name]['outside_text_plane_separation_mm'], atol=1e-8)
        if name == 'white_board':
            path = out / 'gauge_white_board.ply'
            write_ply(path, xyz, laser)
            with path.open() as stream:
                for line in stream:
                    if line.strip() == 'end_header':
                        break
                np.testing.assert_allclose(np.loadtxt(stream, usecols=(0,1,2)), xyz, rtol=0, atol=1e-8)
    return result


def main():
    inputs = frozen_inputs()
    archived = read(BOARD)
    if inputs != archived['inputs']:
        raise ValueError('Frozen input identities differ')
    hashes = {str(BOARD): digest(BOARD), str(PREVIOUS): digest(PREVIOUS)}
    old = read(inputs['laser']['path'])
    seed_path = Path(inputs['laser']['path']).with_name('laser_points.npz')
    hashes[str(seed_path)] = archived['input_sha256'][str(seed_path)]
    checked(seed_path, hashes[str(seed_path)])
    seed_data = np.load(seed_path)
    intr = read(inputs['intrinsics']['path'])
    matrix, distortion = np.array(intr['camera_matrix']), np.array(intr['distortion'])
    original = np.array([old['result'][k]['laser_plane']['coefficients'] for k in LABELS])
    rows = old['stripe_checks']
    split = {role: [i for i,r in enumerate(rows) if r['role'] == role] for role in ('fit', 'holdout')}
    if len(split['fit']) != 17 or split['holdout'] != [2, 5, 9, 13, 18]:
        raise ValueError('Unexpected pose split')
    for row in rows:
        hashes[row['image_path']] = row['image_sha256']
    out = ROOT / 'results/calibration' / (run_id() + '_white_board_adjustment')
    out.mkdir()
    shutil.copyfile(__file__, out / 'source_adjust_white_board_planes.py')
    save(out/'protocol.json', dict(inputs=inputs, split=split, objective='Equal weight per usable pose within each channel; least squares of signed board-normal distances, fixed board poses. No closure or gauge term.',
         support='First original representative per pose, archived Gaussian settings, 30 pixel white patch, opposite stripe farther than 25 px. Historical whole-line coverage >=30 and >=80 px span, white profiles in at least two cells. No 3D residual rejection.',
         selection='Single unbounded tangent-plane least squares from active planes; candidate frozen before historical holdout and gauge. No sphere data.',
         reference='OpenCV camera frame, mm, plane n dot XYZ + d = 0, unit normal.'))
    details = {}
    train = extract(rows, 'fit', archived, seed_data, matrix, distortion, details)
    planes, fit = adjust(train, original)
    candidate = out / 'candidate_planes.json'
    save(candidate, dict(status='offline_only', units='mm', frame='OpenCV camera', inputs=inputs,
                         protocol_sha256=digest(out/'protocol.json'), planes=dict(zip(LABELS, planes.tolist())), fit=fit))
    candidate_hash = digest(candidate)
    print('Candidate frozen. Evaluating holdout and external gauge.', flush=True)
    held = extract(rows, 'holdout', archived, seed_data, matrix, distortion, details)
    prior = read(PREVIOUS)
    models = dict(original=original, previous_joint=np.array(prior['models']['restricted_joint']), white_board=planes)
    board = {name: {role: board_metrics(frames, model) for role, frames in [('fit',train), ('holdout',held)]}
             for name, model in models.items()}
    gauge = gauge_comparison(out, inputs, models, matrix, distortion, prior, hashes)
    np.savez_compressed(out/'board_profiles.npz', **details)
    for path, expected in hashes.items():
        checked(path, expected)
    if frozen_inputs() != inputs or digest(candidate) != candidate_hash:
        raise RuntimeError('Frozen input or candidate changed')
    save(out/'report.json', dict(board=board, gauge=gauge, frozen_calibration=inputs, hashes_verified=hashes,
         candidate_sha256=candidate_hash, limits='Historical holdouts have been analyzed before. Board poses share camera model; gauge covers one face. No absolute dimensions or XYZ validation.'))
    print(out, flush=True)


if __name__ == '__main__':
    main()
