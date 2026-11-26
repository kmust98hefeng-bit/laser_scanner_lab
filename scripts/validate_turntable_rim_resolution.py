"""Measure stationary optical noise and recover known digital rim translations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import fourier_shift, gaussian_filter

from measure_turntable_rim import patch


ROIS = ((1080, 1480, 540, 124), (1250, 1627, 136, 82), (810, 1485, 110, 155))
INJECTED_PX = (-.03, -.014, -.01, -.005, .005, .01, .014, .03)


def make_estimator(frames):
    interior = np.s_[8:-8, 8:-8]
    template = gaussian_filter(np.mean(frames, axis=0, dtype=np.float64), .8)
    dy, dx = np.gradient(template)
    luminance = template[interior].ravel()
    design = np.column_stack((-dx[interior].ravel(), -dy[interior].ravel(),
                              luminance - luminance.mean(), np.ones(luminance.size)))
    horizontal = np.linalg.pinv(design)[0]

    def estimate(image):
        smoothed = gaussian_filter(image.astype(np.float64), .8)
        return float(horizontal @ (smoothed[interior].ravel() - luminance))

    return estimate


def describe(values, times, size):
    groups = len(values) // (2 * size)
    if not groups:
        return None
    means = values[:2 * size * groups].reshape(groups, 2, size).mean(axis=2)
    paired_times = times[:2 * size * groups].reshape(groups, 2, size)
    diffs = means[:, 1] - means[:, 0]
    return {'nonoverlapping_pairs': groups, 'adjacent_window_differences_px': diffs.tolist(),
            'max_abs_difference_px': float(max(abs(diffs))),
            'median_pair_span_ms': float(np.median(paired_times[:, -1, -1] - paired_times[:, 0, 0])),
            'max_pair_span_ms': float(max(paired_times[:, -1, -1] - paired_times[:, 0, 0]))}


def analyze(session):
    paths = sorted(session.glob('frame_*.png'))
    if len(paths) < 8:
        raise ValueError('Need eight frames, four to build templates and four to measure')
    patches = [[] for _ in ROIS]
    timestamps = []
    window = None
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Unreadable frame: {path}')
        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        timestamps.append(metadata['trigger_monotonic_ns'])
        settings = metadata['settings_readback']
        actual = tuple(settings.get('capture_window', (0, 0, image.shape[1], image.shape[0])))
        if actual[2:] != (image.shape[1], image.shape[0]) or (window is not None and actual != window):
            raise ValueError(f'Inconsistent capture window: {path}')
        window = actual
        for samples, (x, y, w, h) in zip(patches, ROIS):
            samples.append(patch(image, (x - window[0], y - window[1], w, h)))
    times = (np.asarray(timestamps, dtype=np.int64) - timestamps[0]) / 1e6
    if min(np.diff(times)) <= 0:
        raise ValueError('Frame timestamps must strictly increase')
    estimators = [make_estimator(samples[:4]) for samples in patches]
    rim, base, desk = [np.array([f(p) for p in samples[4:]]) for f, samples in zip(estimators, patches)]
    held_out_rim = patches[0][4:]
    rim_fft = [np.fft.fftn(p.astype(np.float64)) for p in held_out_rim]
    recovery = {}
    for dx in INJECTED_PX:
        shifted = [estimators[0](np.fft.ifftn(fourier_shift(freq, (0, dx))).real) for freq in rim_fft]
        recovered = np.asarray(shifted) - rim
        recovery[str(dx)] = {'median_recovered_px': float(np.median(recovered)),
                             'max_abs_error_px': float(max(abs(recovered - dx)))}

    def stats(values):
        return {'peak_to_peak_px': float(np.ptp(values)),
                'mad_px': float(np.median(abs(values - np.median(values)))),
                'x_px': values.tolist(),
                'window_pairs': {str(n): describe(values, times[4:], n) for n in (1, 2, 4, 8)}}

    return {'capture': str(session.resolve()), 'template_frames': [p.name for p in paths[:4]],
            'measured_frames': [p.name for p in paths[4:]], 'trigger_times_ms': times[4:].tolist(),
            'median_frame_interval_ms': float(np.median(np.diff(times[4:]))), 'sensor_window': window,
            'sensor_rois': ROIS,
            'rim_minus_base': stats(rim - base), 'rim_minus_desk': stats(rim - desk),
            'base_minus_desk': stats(base - desk), 'injected_shift_recovery': recovery}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, nargs='+')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = {'method': 'First four frames build the template; subsequent frames are held out. '
                        'Known digital shifts are applied only to the rim patch, after image acquisition. '
                        'Trigger times are host timestamps, not measured exposure times.',
              'sessions': [analyze(session) for session in args.session]}
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
