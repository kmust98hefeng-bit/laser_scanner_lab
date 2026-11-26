"""Check short stable following from synchronized motor and optical reports."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from measure_turntable_rim import patch, shift


# Full-sensor coordinates for the fixed left base edge, desk, and two rotating rim patches.
ROIS = ((846, 1598, 182, 126), (810, 1485, 110, 155),
        (1230, 1546, 195, 61), (1080, 1527, 108, 69))


def progression(medians, quiet_groups, floors):
    minimum = np.maximum(floors, 3 * np.ptp(quiet_groups, axis=0))
    increments = np.diff(medians, axis=0)
    return bool(np.all(increments > minimum)), increments.tolist(), minimum.tolist()


def fixed_reference_evidence(paths, *, ordered_capture=False):
    """Compare the full-frame base and desk patches against the first image."""
    motion = [0.0, 0.0]
    min_ecc = 1.0
    reference = None
    last_trigger = -1
    camera_serial = None
    for path in paths:
        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if ordered_capture:
            trigger = metadata['trigger_monotonic_ns']
            serial = metadata['camera']['serial']
            if type(trigger) is not int or trigger <= last_trigger:
                raise ValueError(f'Fixed reference captures are out of time order in {path}')
            if not serial or (camera_serial is not None and serial != camera_serial):
                raise ValueError(f'Fixed reference camera changed in {path}')
            last_trigger, camera_serial = trigger, serial
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != metadata['image_sha256']:
            raise ValueError(f'Fixed reference image hash mismatch in {path}')
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError(f'Unreadable fixed reference image in {path}')
        current = [patch(frame, roi) for roi in ROIS[:2]]
        if reference is None:
            reference = current
        for index, (anchor, sample) in enumerate(zip(reference, current)):
            offset, score = shift(anchor, sample)
            motion[index] = max(motion[index], float(np.linalg.norm(offset)))
            min_ecc = min(min_ecc, score)
    if reference is None:
        raise ValueError('No fixed reference images')
    return {'fixed_reference_max_shift_px': motion, 'min_ecc': min_ecc,
            'fixed_references_pass': max(motion) <= .2 and min_ecc >= .95}


def check(motion, optical):
    if (motion.get('status') != 'bounded_observation_complete'
            or motion.get('end_reason') != 'motor_tracking_window_complete'
            or not motion.get('stop', {}).get('confirmed') or not motion.get('settled_in_bound')):
        raise ValueError('No verified continuous motor tracking and disabled stop')
    start, end = motion['tracking_interval_monotonic_ns']
    if end - start < 600_000_000 or end > motion['disable_request_monotonic_ns']:
        raise ValueError('Motor tracking window did not cover 0.6 seconds before stop')
    if (optical['status'] != 'offline_photometric_replay'
            or Path(optical['session']).resolve() != Path(motion['camera_session']).resolve()):
        raise ValueError('Optical replay does not belong to the motion capture')
    reference_rpm = motion.get('signed_reference_rpm', 4)  # Older start reports were positive only.
    if type(reference_rpm) is not int or reference_rpm not in (-4, 2, 3, 4):
        raise ValueError('Unsupported signed start reference')
    direction = -1 if reference_rpm < 0 else 1
    frames = optical['frames']
    edges = [start + i * 150_000_000 for i in range(5)]
    quiet = [f for f in frames if f['received_monotonic_ns'] < motion['start_monotonic_ns']][-12:]
    moving = [[f for f in frames if lo <= f['trigger_monotonic_ns']
               and f['received_monotonic_ns'] <= hi] for lo, hi in zip(edges, edges[1:])]
    stopped = [f for f in frames if f['trigger_monotonic_ns'] > motion['stop_verified_monotonic_ns']]
    if len(quiet) < 12 or min(map(len, moving)) < 2 or len(stopped) < 4:
        raise ValueError('Incomplete optical coverage of the baseline, following window or verified stop')
    timing = [f['trigger_monotonic_ns'] for group in moving for f in group]
    if max(np.diff([start, *timing, edges[-1]])) > 100_000_000:
        raise ValueError('Gap in optical coverage inside the motor tracking window')

    ox, oy, width, height = optical['sensor_window_xywh']

    def patches(frame):
        raw = Path(frame['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != frame['sha256']:
            raise ValueError('Capture image hash changed')
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (height, width):
            raise ValueError('Unexpected optical image size')
        return [patch(image, (x - ox, y - oy, w, h)) for x, y, w, h in ROIS]

    reference = patches(quiet[0])

    def positions(group):
        rows = []
        for frame in group:
            matches = [shift(a, b) for a, b in zip(reference, patches(frame))]
            base, desk, *rims = [np.asarray(xy) for xy, _ in matches]
            if (min(score for _, score in matches) < .95
                    or max(np.linalg.norm(base), np.linalg.norm(desk)) > .2
                    or np.linalg.norm(base - desk) > .2):
                raise ValueError('Fixed reference moved or optical match degraded')
            rows.append([-frame['yaw_deg'], *(ref[0] - rim[0] for rim in rims for ref in (base, desk))])
        return direction * np.asarray(rows)

    quiet_data = positions(quiet)
    quiet_groups = np.median(quiet_data.reshape(4, 3, 5), axis=1)
    medians = np.asarray([np.median(positions(group), axis=0) for group in moving])
    passed, increments, minimum = progression(medians, quiet_groups, np.array([.004, .025, .025, .025, .025]))
    stop_data = positions(stopped)
    stop_limit = np.maximum([.004, .05, .05, .05, .05], 3 * np.ptp(quiet_data, axis=0))
    stop_scatter = np.ptp(stop_data, axis=0)
    stopped_in_place = bool(np.all(stop_scatter <= stop_limit)
                            and np.all(np.median(stop_data, axis=0) - quiet_groups[0] > minimum))
    return {'status': 'short_tracking_verified' if passed and stopped_in_place else 'short_tracking_unverified',
            'signed_reference_rpm': reference_rpm,
            'tracking_interval_ns': [start, edges[-1]], 'tracking_frame_counts': list(map(len, moving)),
            'channels': ['board_deg', 'rim_1_vs_base_px', 'rim_1_vs_desk_px', 'rim_2_vs_base_px', 'rim_2_vs_desk_px'],
            'increments': increments, 'minimum_increments': minimum, 'progression_verified': passed,
            'post_stop_frame_count': len(stopped), 'post_stop_scatter': stop_scatter.tolist(),
            'post_stop_scatter_limit': stop_limit.tolist(), 'optical_stop_verified': stopped_in_place}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', type=Path)
    parser.add_argument('optical', type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = check(json.loads(args.motion.read_text(encoding='utf-8')),
                       json.loads(args.optical.read_text(encoding='utf-8')))
    except (OSError, TypeError, ValueError, KeyError, cv2.error) as exc:
        result = {'status': 'short_tracking_unverified', 'reason': str(exc)}
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"{result['status']}: {args.report.resolve()}")
    return int(result['status'] != 'short_tracking_verified')


if __name__ == '__main__':
    raise SystemExit(main())
