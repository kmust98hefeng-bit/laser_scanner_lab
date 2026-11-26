"""Measure settled bare-platter angles from four nominal CAD counterbores."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from measure_turntable_angle import checkerboard_pose
from measure_turntable_board_photometric import load_capture, read_json
from measure_turntable_rim import patch, shift


BASE_ROI = (1250, 1627, 136, 82)
DESK_ROI = (810, 1485, 110, 155)
TRACK_RANGE = (36, 19)


def dark_ellipse(image, seed, threshold):
    """Fit the dark opening near the template center, rejecting a clipped contour."""
    x, y = np.rint(seed).astype(int)
    w, h = 38, 21
    crop = image[y-h:y+h, x-w:x+w]
    if crop.shape != (2*h, 2*w):
        raise ValueError('Counterbore crop is outside the image')
    smooth = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), .8)
    mask = (smooth < threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    matches = [contour for contour in contours
               if len(contour) > 12 and cv2.pointPolygonTest(contour, (w, h), False) >= 0]
    if len(matches) != 1:
        raise ValueError(f'Expected one dark counterbore near full-sensor pixel ({x}, {y})')
    contour = matches[0].reshape(-1, 2)
    if np.any(contour.min(axis=0) <= (0, 0)) or np.any(contour.max(axis=0) >= (2*w-1, 2*h-1)):
        raise ValueError(f'Counterbore contour clips the local crop near ({x}, {y})')
    center, dimensions, _ = cv2.fitEllipse(matches[0])
    if not 8 <= min(dimensions) <= 32 or not 28 <= max(dimensions) <= 73:
        raise ValueError(f'Unexpected counterbore dimensions near ({x}, {y})')
    return np.asarray(center) + (x-w, y-h)


def make_templates(reference, centers):
    templates = []
    for center in centers:
        x, y = np.rint(center).astype(int)
        hx, hy = 36, 14
        crop = reference[y-hy:y+hy, x-hx:x+hx]
        if crop.shape != (2*hy, 2*hx) or np.std(crop) < 1:
            raise ValueError(f'Expected visible counterbore at ({x}, {y})')
        templates.append((x, y, crop.astype(np.float32)))
    return templates


def track_centers(image, templates, threshold):
    centers, scores = [], []
    dx, dy = TRACK_RANGE
    for x, y, template in templates:
        hy, hx = (length // 2 for length in template.shape)
        search = image[y-hy-dy:y+hy+dy, x-hx-dx:x+hx+dx].astype(np.float32)
        if search.shape != (2*(hy+dy), 2*(hx+dx)):
            raise ValueError(f'Counterbore search window at ({x}, {y}) clips the image')
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, best = cv2.minMaxLoc(response)
        if score < .7 or not 0 < best[0] < 2*dx or not 0 < best[1] < 2*dy:
            raise ValueError(f'Counterbore near ({x}, {y}) has no reliable bounded match')
        center = (x - dx + best[0], y - dy + best[1])
        centers.append(dark_ellipse(image, center, threshold))
        scores.append(float(score))
    return np.asarray(centers), scores


def center_rotation(rotations):
    anchor = rotations[0]
    changes = Rotation.from_matrix(np.asarray(rotations) @ anchor.T).as_rotvec()
    center = np.median(changes, axis=0)
    scatter = np.rad2deg(np.max(np.linalg.norm(changes - center, axis=1)))
    return Rotation.from_rotvec(center).as_matrix() @ anchor, float(scatter)


def axis_delta(first, second, axis):
    vector = Rotation.from_matrix(second @ first.T).as_rotvec(degrees=True)
    axial = float(vector @ axis)
    return {'camera_axis_deg': axial, 'motor_positive_axis_deg': -axial,
            'rotation_magnitude_deg': float(np.linalg.norm(vector)),
            'off_axis_deg': float(np.linalg.norm(vector - axial * axis))}


def check_round_trip(sessions, tolerance):
    start, forward, returned = sessions
    scatter = [group['rotation_scatter_deg'] for group in sessions]
    out = forward['relative_to_previous']
    back = returned['relative_to_previous']
    closure = returned['relative_to_start']
    forward_pass = max(abs(out['motor_positive_axis_deg'] - 5), out['off_axis_deg']) + sum(scatter[:2]) <= tolerance
    reverse_pass = max(abs(back['motor_positive_axis_deg'] + 5), back['off_axis_deg']) + sum(scatter[1:]) <= tolerance
    closure_pass = closure['rotation_magnitude_deg'] + scatter[0] + scatter[2] <= tolerance
    return {'tolerance_deg': tolerance, 'forward_pass': forward_pass, 'reverse_pass': reverse_pass,
            'closure_pass': closure_pass, 'all_pass': forward_pass and reverse_pass and closure_pass,
            'scope': 'Optical settled-position check only. Confirm stopping and drive state separately.'}


def measure_session(images, frames, templates, references, geometry, threshold):
    obj, matrix, distortion = geometry
    rotations = []
    for image, frame in zip(images, frames):
        centers, scores = track_centers(image, templates, threshold)
        orientation, origin, rms, ambiguous = checkerboard_pose(centers, obj, matrix, distortion)
        if ambiguous or rms > .8:
            raise ValueError(f'Unreliable planar pose in {Path(frame["path"]).name}, RMS={rms:.3f} px')
        base, desk = [shift(template, patch(image, roi))
                      for template, roi in zip(references, (BASE_ROI, DESK_ROI))]
        if min(base[1], desk[1]) < .95 or max(np.linalg.norm(base[0]), np.linalg.norm(desk[0])) > .2:
            raise ValueError(f'Fixed reference changed in {Path(frame["path"]).name}')
        frame.update(counterbore_centers_full_xy_px=centers.tolist(), template_scores=scores,
                     rotation_cad_to_camera=orientation.tolist(), center_camera_mm=origin.tolist(), pose_rms_px=rms,
                     base_shift_px=base[0], desk_shift_px=desk[0], fixed_reference_scores=[base[1], desk[1]])
        rotations.append(orientation)
    return center_rotation(rotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='Stationary full-frame baseline session')
    parser.add_argument('--compare', type=Path, nargs='+', default=(), help='Ordered stationary comparison sessions')
    parser.add_argument('--intrinsics', required=True, type=Path)
    parser.add_argument('--axis', required=True, type=Path, help='Counterbore axis prior report')
    parser.add_argument('--axis-fit-index', type=int, default=0)
    parser.add_argument('--seed-centers', nargs=8, type=float,
                        metavar=('X0', 'Y0', 'X1', 'Y1', 'X2', 'Y2', 'X3', 'Y3'),
                        help='Four current full-sensor seed pixels in the CAD prior point order')
    parser.add_argument('--round-trip-tolerance-deg', type=float, help='Check ordered 0, +5 and returned 0 sessions')
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    tolerance = args.round_trip_tolerance_deg
    if args.axis_fit_index < 0:
        parser.error('Axis fit index must be nonnegative')
    if tolerance is not None and (not 0 < tolerance < 2.5 or len(args.compare) != 2):
        parser.error('Round-trip checking needs exactly two comparison sessions and tolerance in (0, 2.5) degrees')
    intrinsics = read_json(args.intrinsics)
    prior = read_json(args.axis)
    fit = prior['fits'][args.axis_fit_index]
    root, = (row for row in fit['roots'] if row['index'] == fit['lower_reprojection_root_index'])
    axis = np.asarray(root['platter_normal_camera_up'])
    seeds = (np.asarray([region['seed_xy_px'] for region in fit['regions']]) if args.seed_centers is None
             else np.asarray(args.seed_centers).reshape(4, 2))
    if (seeds.shape != (4, 2) or not np.isfinite(seeds).all() or np.any(seeds < 0)
            or np.any(seeds >= intrinsics['image_size']) or len(np.unique(np.rint(seeds), axis=0)) != 4):
        parser.error('Expected four distinct, finite seed pixels inside the full sensor')
    threshold = fit['dark_threshold_exclusive']
    geometry = (np.asarray(prior['top_face_model_centers_relative_to_plate_center_mm']),
                np.asarray(intrinsics['camera_matrix']), np.asarray(intrinsics['distortion']))

    sessions, group_rotations = [], []
    templates = references = initial_settings = None
    for session in (args.session, *args.compare):
        images, frames, window, settings = load_capture(session, intrinsics, (740, 1220, 960, 500))
        if window != (0, 0, *intrinsics['image_size']) or len(images) < 4:
            raise ValueError('Each settled position needs at least four full-sensor frames')
        if templates is None:
            initial_settings = settings
            reference = np.mean(images[:4], axis=0)
            for seed in seeds:
                dark_ellipse(reference, seed, threshold)
            templates = make_templates(reference, seeds)
            references = [patch(reference, roi) for roi in (BASE_ROI, DESK_ROI)]
        elif settings != initial_settings:
            raise ValueError('Camera settings differ between stations')
        rotation, scatter = measure_session(images, frames, templates, references, geometry, threshold)
        group_rotations.append(rotation)
        sessions.append({'session': str(session.resolve()), 'frames': frames, 'rotation_scatter_deg': scatter,
                         'median_rotation_cad_to_camera': rotation.tolist(),
                         'relative_to_start': axis_delta(group_rotations[0], rotation, axis),
                         'relative_to_previous': None if len(group_rotations) == 1 else
                         axis_delta(group_rotations[-2], rotation, axis)})
    report = {'status': 'offline_bare_platter_measurement', 'sessions': sessions,
              'axis_prior': str(args.axis.resolve()), 'axis_fit_index': args.axis_fit_index,
              'intrinsics': str(args.intrinsics.resolve()), 'camera_settings': initial_settings,
              'seed_centers_full_xy_px': seeds.tolist(),
              'seed_source': 'axis_prior' if args.seed_centers is None else 'explicit_cli',
              'dark_threshold_exclusive': threshold, 'template_search_half_range_xy_px': TRACK_RANGE,
              'limitations': 'Requires the four unobscured counterbores, identical full sensor settings and a fixed camera. '
                             'Planar pose uses nominal CAD and thresholded ellipse centers. Static scatter and '
                             'digital warps do not certify real 5-degree accuracy or an executed move.'}
    if tolerance is not None:
        report['round_trip'] = check_round_trip(sessions, tolerance)
    with args.report.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(args.report.resolve())
    return int(tolerance is not None and not report['round_trip']['all_pass'])


if __name__ == '__main__':
    raise SystemExit(main())
