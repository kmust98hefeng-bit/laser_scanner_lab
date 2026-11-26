"""Offline timing and image inspection of a bounded moving-capture trial."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scanner_app.core import ROOT, run_id


def describe(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    return {'count': len(a), 'min': float(a.min()), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def track(images, metas):
    first = images[0]
    mask = np.zeros_like(first)
    # Fixed image patch inside the cup body, excluding rim, lid, and base.
    mask[870:1640, 1150:1660] = 255
    bright = cv2.dilate((first > 100).astype('uint8'), np.ones((25, 25), np.uint8))
    mask[bright != 0] = 0
    initial = cv2.goodFeaturesToTrack(first, maxCorners=160, qualityLevel=.02,
                                    minDistance=12, mask=mask, blockSize=7)
    if initial is None:
        return {'status': 'no_texture'}
    points = initial.copy()
    active = np.ones(len(points), dtype=bool)
    rows = []
    initial_patch = None
    for i in range(1, len(images)):
        next_points, success, _ = cv2.calcOpticalFlowPyrLK(images[i-1], images[i], points, None,
            winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .001))
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(images[i], images[i-1], next_points, None,
            winSize=(25, 25), maxLevel=3)
        fb = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
        active &= success[:, 0].astype(bool) & reverse[:, 0].astype(bool) & (fb < .5)
        displacement = np.linalg.norm((next_points - points).reshape(-1, 2), axis=1)
        dt = (metas[i]['trigger_perf_counter_ns'] - metas[i-1]['trigger_perf_counter_ns']) / 1e9
        phase = metas[i]['capture_phase']
        same = phase == metas[i-1]['capture_phase']
        rows.append({'frame_index': i, 'phase': phase, 'same_phase': same,
                     'retained_features': int(active.sum()), 'dt_s': dt,
                     'displacement_px': describe(displacement[active]),
                     'exposure_travel_estimate_px': describe(displacement[active] / dt * .008)
                     if dt > 0 and same else None})
        points = next_points
    return {'status': 'tracked', 'initial_features': len(initial),
            'endpoint_feature_displacement_px': describe(np.linalg.norm((points-initial).reshape(-1,2), axis=1)[active]),
            'note': 'LK motion and 8 ms travel estimates; not direct laser-center accuracy or a blur PSF measurement',
            'pairs': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    source = json.loads(args.report.read_text(encoding='utf-8'))
    capture = Path(source['capture_dir'])
    output = ROOT / 'results/scans' / (run_id() + '_cup_continuous_analysis')
    output.mkdir(parents=True)
    rows, images, errors = [], [], []
    for path in sorted(capture.glob('frame_*.png')):
        metadata = path.with_suffix('.json')
        if not metadata.exists():
            errors.append({'image': str(path), 'reason': 'missing committed metadata; excluded'})
            continue
        row = json.loads(metadata.read_text(encoding='utf-8'))
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError('Raw image hash mismatch')
        image = cv2.imread(str(path), 0)
        if image is None or image.shape != (2048, 2448):
            raise ValueError('Cannot decode complete full-sensor image')
        row['image'] = str(path)
        rows.append(row)
        images.append(image)
    motion = source['motion']
    moving = motion['motion_samples']
    axis = json.loads(Path(source['inputs']['axis']['path']).read_text())
    scale = axis['encoder_angle_model']['degrees_per_count']
    times = np.array([(r['host_read_start_ns'] + r['host_read_end_ns']) / 2e9 for r in moving])
    angles = np.array([r['encoder_offset'] * scale for r in moving])
    spans = np.array([(r['host_read_end_ns'] - r['host_read_start_ns']) / 1e9 for r in moving])
    frame_estimates = []
    for row in rows:
        a, b = row['trigger_perf_counter_ns'] / 1e9, row['received_perf_counter_ns'] / 1e9
        if row['capture_phase'] != 'during_trial' or a < times[0] or b > times[-1]:
            continue
        # These are sensitivity intervals, NOT proven exposure/encoder latch bounds.
        # Device latch latency and camera timestamp convention are not yet verified.
        estimate = float(np.interp((a+b)/2, times, angles))
        delta = float(np.interp(b, times, angles) - np.interp(a, times, angles))
        frame_estimates.append({'frame_number': row['frame_number'],
            'estimated_angle_at_host_window_midpoint_deg': estimate,
            'angle_change_over_trigger_receive_window_deg': delta,
            'timing_status': 'diagnostic interpolation only; unvalidated exposure synchronization'})
    mids = [r for r in rows if r['capture_phase'] == 'during_trial']
    intervals = np.diff([r['trigger_perf_counter_ns'] / 1e9 for r in mids])
    output_data = {
        'source_report': str(args.report.resolve()), 'source_status': source['status'],
        'raw_images_verified': len(rows), 'uncommitted_files': errors,
        'phases': {p: sum(r['capture_phase'] == p for r in rows) for p in {r['capture_phase'] for r in rows}},
        'motion_status': motion['status'],
        'settled_encoder_predicted_degrees': motion['settled_net_encoder_counts'] * scale,
        'angle_source': 'frozen camera-calibrated motor encoder relation; not independent table metrology',
        'motion_interval_until_stop_attempt_s': motion['motion_interval_until_stop_attempt_s'],
        'moving_feedback_sample_intervals_ms': describe(np.diff(times)*1000),
        'serial_read_windows_ms': describe(spans*1000),
        'trigger_receive_ms': describe([(r['received_perf_counter_ns']-r['trigger_perf_counter_ns'])/1e6 for r in mids]),
        'moving_frame_intervals_ms': describe(intervals*1000),
        'moving_capture_fps': float(1/np.median(intervals)) if len(intervals) else None,
        'moving_frame_number_steps': describe(np.diff([r['frame_number'] for r in mids])),
        'observed_encoder_motor_rpm': describe([r['encoder_estimated_motor_rpm'] for r in moving]),
        'per_frame_diagnostic_angles': frame_estimates,
        'texture_tracking': track(images, rows),
        'camera_trigger_receive_angle_change_deg': describe([r['angle_change_over_trigger_receive_window_deg'] for r in frame_estimates]),
        'full_circle_acceptance': False,
        'limitations': [
            'Exposure to encoder time alignment remains unverified; host window midpoint is not exposure truth.',
            '3-second bounded motion does not validate approximately 108 seconds of unbroken full-circle motion.',
            'Printed paper cup is a qualitative surface test, not a known-shape or flatness reference.',
            'Only the laser-illuminated height band can be reconstructed by rotation alone; full cup height is not covered.',
            'Original calibration files remain unchanged; no plane fit or cup shape adjustment has been applied.'],
    }
    picks = [0, 3, min(len(images)-1, len(images)//2), len(images)-1]
    tiles = []
    for index in picks:
        tile = cv2.cvtColor(cv2.resize(images[index], (612, 512)), cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0,0), (611,32), (0,0,0), -1)
        cv2.putText(tile, f"{index}: {rows[index]['capture_phase']}", (10,23),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(output/'contact_sheet.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    (output/'report.json').write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(output/'report.json')
    print(json.dumps({k: output_data[k] for k in ['source_status','raw_images_verified','phases',
        'motion_status','settled_encoder_predicted_degrees','moving_capture_fps','serial_read_windows_ms',
        'trigger_receive_ms','camera_trigger_receive_angle_change_deg']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
