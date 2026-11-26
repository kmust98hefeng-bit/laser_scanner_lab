"""Replay timestamped checkerboard images using a fixed platter-normal yaw model."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from measure_turntable_angle import checkerboard_pose
from scanner_app.core import detect_board


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_capture(session, intrinsics, roi):
    images, frames = [], []
    window = None
    settings = None
    for path in sorted(session.glob('frame_*.png')):
        row = read_json(path.with_suffix('.json'))
        raw = path.read_bytes()
        if (row['camera']['serial'] != intrinsics['serial'] or row['pixel_format'] != 'Mono8'
                or hashlib.sha256(raw).hexdigest() != row['image_sha256']):
            raise ValueError(f'Unexpected camera, format or image hash in {path.name}')
        current = row['settings_readback']
        size = (row['width'], row['height'])
        actual = tuple(current.get('capture_window', (0, 0, *size)))
        ox, oy, width, height = actual
        if (actual[2:] != size or min(ox, oy) < 0
                or ox + width > intrinsics['image_size'][0] or oy + height > intrinsics['image_size'][1]):
            raise ValueError(f'Invalid sensor window in {path.name}')
        if window is not None and (window != actual or current != settings):
            raise ValueError('Camera configuration changed within the replay')
        if frames and row['trigger_monotonic_ns'] <= frames[-1]['trigger_monotonic_ns']:
            raise ValueError(f'Non-increasing trigger timestamps in {path.name}')
        x, y, w, h = roi
        lx, ly = x - ox, y - oy
        if min(lx, ly) < 0 or lx + w > width or ly + h > height:
            raise ValueError('Sensor window does not contain the complete photometric ROI')
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (height, width) or image.dtype != np.uint8:
            raise ValueError(f'Cannot decode the expected Mono8 layout in {path.name}')
        images.append(image)
        frames.append({'path': str(path.resolve()), 'sha256': row['image_sha256'],
                       'frame_number': row['frame_number'],
                       'trigger_monotonic_ns': row['trigger_monotonic_ns'],
                       'received_monotonic_ns': row['received_monotonic_ns'],
                       'device_timestamp_ticks': row.get('device_timestamp_ticks')})
        window, settings = actual, current
    if not frames:
        raise ValueError('No original frame PNGs found')
    return np.asarray(images), frames, window, settings


def paired_windows(angles, timestamps):
    windows = []
    for count in (1, 2, 4, 8):
        pairs = len(angles) // (2 * count)
        if not pairs:
            continue
        medians = np.median(angles[:pairs * 2 * count].reshape(-1, count), axis=1)
        differences = medians[1::2] - medians[::2]
        groups = timestamps[:pairs * 2 * count].reshape(-1, 2 * count)
        spans = (groups[:, -1] - groups[:, 0]) / 1e6
        windows.append({'frames_per_median': count, 'pairs': pairs,
                        'difference_deg': differences.tolist(),
                        'max_abs_difference_deg': float(max(abs(differences))),
                        'median_span_ms': float(np.median(spans)), 'max_span_ms': float(max(spans))})
    return windows


def fit_photometric(images, reference, roi, window, rotation, origin, matrix, distortion, axis, center):
    x, y, w, h = roi
    lx, ly = x - window[0], y - window[1]
    ref = reference[ly:ly+h, lx:lx+w]
    smooth = cv2.GaussianBlur(ref, (0, 0), .8)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    yy, xx = np.where((magnitude > np.quantile(magnitude, .90)) & (np.indices(ref.shape)[1] % 2 == 0))
    if len(xx) < 100:
        raise ValueError('Insufficient checkerboard image gradients in the ROI')
    pixels = np.column_stack((xx + x, yy + y)).astype(float)
    normalized = cv2.undistortPoints(pixels, matrix, distortion).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(pixels))))
    normal = rotation[:, 2]
    incidence = rays @ normal
    if np.min(abs(incidence)) < .05:
        raise ValueError('Checkerboard ray-plane intersection is ill-conditioned')
    points = rays * ((normal @ origin) / incidence)[:, None]
    if np.any(points[:, 2] <= 0):
        raise ValueError('Template checkerboard plane lies behind the camera')

    def project(xyz):
        zeros = np.zeros(3)
        return cv2.projectPoints(xyz, zeros, zeros, matrix, distortion)[0].reshape(-1, 2)

    initial = project(points)
    step = .01
    yaw = cv2.Rodrigues(axis * np.deg2rad(step))[0]
    moved = [(points - center) @ yaw.T + center, *(points + step * direction for direction in np.eye(3))]
    shifts = [(project(xyz) - initial) / step for xyz in moved]

    def interpolate(rows, columns):
        return map_coordinates(smooth, np.stack((rows, columns)), order=3, mode='nearest')

    half = .025
    gradients = np.column_stack((interpolate(yy, xx+half) - interpolate(yy, xx-half),
                                 interpolate(yy+half, xx) - interpolate(yy-half, xx))) / (2 * half)
    jacobian = [-np.einsum('ij,ij->i', shift, gradients) for shift in shifts]
    brightness = ref[yy, xx] / 255
    u, v = (xx - w / 2) / w, (yy - h / 2) / h
    design = np.column_stack((*jacobian, brightness, np.ones(len(xx)), u, v, u*brightness, v*brightness))
    differences = []
    for image in images:
        crop = image[ly:ly+h, lx:lx+w].astype(float)
        blurred = cv2.GaussianBlur(crop, (0, 0), .8)
        differences.append(blurred[yy, xx] - smooth[yy, xx])
    observed = np.asarray(differences)
    fitted, _, rank, _ = np.linalg.lstsq(design, observed.T, rcond=None)
    if rank != design.shape[1]:
        raise ValueError('Photometric parameters are not identifiable in this template')
    residual = np.sqrt(np.mean((observed - fitted.T @ design.T) ** 2, axis=1))
    return fitted.T, residual, len(xx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--intrinsics', required=True, type=Path)
    parser.add_argument('--axis', required=True, type=Path, help='Counterbore axis prior report')
    parser.add_argument('--axis-fit-index', type=int, default=0)
    parser.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'), default=(820, 390, 870, 570))
    parser.add_argument('--template-count', type=int, default=4)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if args.template_count < 2 or min(args.roi[2:]) < 16 or args.axis_fit_index < 0:
        parser.error('Expected at least two template frames, a 16x16 ROI and a nonnegative axis fit index')
    intrinsics = read_json(args.intrinsics)
    fit = read_json(args.axis)['fits'][args.axis_fit_index]
    prior, = (row for row in fit['roots'] if row['index'] == fit['lower_reprojection_root_index'])
    axis = np.asarray(prior['platter_normal_camera_up'])
    center = np.asarray(prior['top_center_camera_mm'])
    if axis.shape != (3,) or center.shape != (3,) or not np.isfinite(center).all() or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError('Expected a finite camera-coordinate center and unit axis normal')
    images, frames, window, settings = load_capture(args.session, intrinsics, args.roi)
    if len(images) < args.template_count + 2:
        raise ValueError('Need at least two held-out images after the stationary template')
    reference = np.mean(images[:args.template_count], axis=0)
    board = detect_board(reference.astype(np.uint8), 11, 8)
    if not board['found']:
        raise ValueError('Template does not show a complete 11x8 checkerboard')
    grid = np.mgrid[0:11, 0:8].T.reshape(-1, 2) * 10
    obj = np.column_stack((grid, np.zeros(len(grid))))
    matrix = np.asarray(intrinsics['camera_matrix'])
    distortion = np.asarray(intrinsics['distortion'])
    rotation, origin, rms, ambiguous = checkerboard_pose(np.asarray(board['corners']) + window[:2],
                                                         obj, matrix, distortion)
    if ambiguous:
        raise ValueError('Ambiguous checkerboard template pose')
    fitted, residual, samples = fit_photometric(images, reference, args.roi, window, rotation, origin,
                                               matrix, distortion, axis, center)
    for frame, parameters, error in zip(frames, fitted, residual):
        frame.update(yaw_deg=float(parameters[0]), nuisance_translation_mm=parameters[1:4].tolist(),
                     photometric_residual_gray_levels=float(error))
    timestamp = np.array([frame['trigger_monotonic_ns'] for frame in frames], dtype=np.int64)
    start = args.template_count
    report = {'status': 'offline_photometric_replay', 'session': str(args.session.resolve()),
              'intrinsics': str(args.intrinsics.resolve()), 'axis_prior': str(args.axis.resolve()),
              'axis_fit_index': args.axis_fit_index, 'axis_camera': axis.tolist(),
              'axis_center_camera_mm': center.tolist(), 'sensor_window_xywh': window, 'roi_full_xywh': args.roi,
              'camera_settings': settings, 'stationary_template_frame_count': start,
              'template_pose_rms_px': rms, 'template_gradient_samples': samples, 'frames': frames,
              'median_trigger_interval_ms': float(np.median(np.diff(timestamp)) / 1e6),
              'adjacent_disjoint_windows': paired_windows(fitted[start:, 0], timestamp[start:]),
              'limitations': 'A yaw estimate assumes a stationary camera and rigid board attachment. '
                             'Timing is the host trigger, not a measured exposure start. Only use paired '
                             'window differences as a noise check for a stationary session. Image fit alone '
                             'does not certify absolute angle or independent platter micro-motion.'}
    with args.report.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(args.report.resolve())


if __name__ == '__main__':
    main()
