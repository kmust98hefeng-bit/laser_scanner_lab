"""Track engraved rim features and a fixed-base reference in original frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def patch(image, roi):
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) < 16 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError('ROI outside the frame or too small')
    data = image[y:y+h, x:x+w].astype(np.float32)
    if data.std() < 1:
        raise ValueError('ROI has insufficient texture')
    return data


def shift(reference, sample):
    transform = np.eye(2, 3, dtype=np.float32)
    score, transform = cv2.findTransformECC(reference, sample, transform, cv2.MOTION_TRANSLATION,
                                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6))
    if score < .85 or np.linalg.norm(transform[:, 2]) > 8:
        raise ValueError('Patch motion or match confidence is outside the small-motion model')
    return [float(v) for v in transform[:, 2]], float(score)


def assess_steady_rim(rows, command_s, tracking_interval_s, direction):
    """Verify five continuous seconds of motion relative to the fixed base."""
    if tracking_interval_s is None:
        return {'passed': False, 'reason': 'No five-second motor tracking window'}
    start, end = tracking_interval_s
    times = np.asarray([row['trigger_monotonic_ns'] / 1e9 for row in rows])
    position = np.asarray([row['rim_shift_px'][0] - row['base_shift_px'][0] for row in rows])
    if direction not in (-1, 1) or start < command_s or end - start < 5:
        return {'passed': False, 'reason': 'Invalid tracking interval or direction'}
    before = (times >= command_s - 1) & (times < command_s)
    if np.count_nonzero(before) < 10 or np.ptp(times[before]) < .8:
        return {'passed': False, 'reason': 'Insufficient stationary optical samples'}
    baseline = position[before]
    noise_px = float(np.quantile(np.abs(baseline - np.median(baseline)), .99))
    motion_floor_px_s = max(.15, 4 * noise_px)
    slopes = []
    for second in range(5):
        lo, hi = start + second, start + second + 1
        window = (times >= lo) & (times <= hi)
        t = times[window]
        if len(t) < 10 or np.max(np.diff(np.r_[lo, t, hi])) > .15:
            return {'passed': False, 'reason': 'Incomplete optical coverage inside tracking interval'}
        if any(row['reference_disagreement_px'] > .2 or min(row['scores']) < .95
               for row, selected in zip(rows, window) if selected):
            return {'passed': False, 'reason': 'Optical references disagreed or lost their match'}
        centered = t - np.mean(t)
        slopes.append(float(direction * (centered @ position[window]) / (centered @ centered)))
    typical = float(np.median(slopes))
    passed = all(slope >= motion_floor_px_s and abs(slope - typical) <= .25 * typical for slope in slopes)
    return {'passed': passed, 'reason': None if passed else 'Rim motion was too small or varied across one-second windows',
            'signed_rim_slopes_px_s': slopes, 'motion_floor_px_s': motion_floor_px_s,
            'tracking_interval_s': [start, start + 5]}


def analyze(session, rim_roi, base_roi, reference_rois=()):
    frames = sorted(session.glob('frame_*.png'))
    if len(frames) < 3:
        raise ValueError('Need at least three original capture frames')
    rows = []
    reference = None
    for path in frames:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Could not read {path.name}')
        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        timestamp = metadata['trigger_monotonic_ns']
        if rows and timestamp <= rows[-1]['trigger_monotonic_ns']:
            raise ValueError('Frame trigger timestamps must increase')
        patches = [patch(image, roi) for roi in (rim_roi, base_roi, *reference_rois)]
        if reference is None:
            reference = patches
        rim, rim_score = shift(reference[0], patches[0])
        base, base_score = shift(reference[1], patches[1])
        row = {'file': path.name, 'trigger_monotonic_ns': timestamp, 'rim_shift_px': rim,
               'base_shift_px': base, 'relative_rim_shift_px': [rim[i] - base[i] for i in (0, 1)],
               'rim_score': rim_score, 'base_score': base_score}
        if reference_rois:
            other = [shift(ref, actual) for ref, actual in zip(reference[2:], patches[2:])]
            shifts = [base, *(xy for xy, _ in other)]
            disagreement = max(float(np.linalg.norm(np.subtract(a, b))) for a in shifts for b in shifts)
            row['additional_reference_shifts_px'] = [xy for xy, _ in other]
            row['reference_disagreement_px'] = disagreement
            row['reference_consistent'] = disagreement <= .2
            if not row['reference_consistent']:
                row['relative_rim_shift_px'] = None
        rows.append(row)
    inconsistent = sum(not row.get('reference_consistent', True) for row in rows)
    return {'status': 'reference_disagreement' if inconsistent else 'complete', 'source_session': str(session.resolve()),
            'rim_roi': rim_roi, 'base_roi': base_roi, 'reference_rois': reference_rois,
            'inconsistent_frames': inconsistent, 'frames': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--rim', nargs=4, type=int, required=True)
    parser.add_argument('--base', nargs=4, type=int, required=True)
    parser.add_argument('--reference', nargs=4, type=int, action='append', default=[],
                        help='Additional fixed-base or desk ROI; may be supplied multiple times')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = analyze(args.session, args.rim, args.base, args.reference)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        report = {'status': 'failed', 'error': str(exc)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({'status': report['status'], 'frames': len(report.get('frames', [])),
                      'error': report.get('error'), 'report': str(args.report.resolve())}))
    return int(report['status'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())
