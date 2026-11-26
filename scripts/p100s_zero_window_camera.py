"""Check stationary table features online during the PA5 preflight."""

import numpy as np

from check_turntable_short_start import ROIS
from measure_turntable_rim import patch, shift
from p100s_torque_camera_capture import TorqueCameraCapture


class ZeroWindowCamera(TorqueCameraCapture):
    ROIS = ROIS
    MAX_FRAMES = 180
    MAX_FRAME_GAP_NS = 110_000_000

    def _patches(self, pixels):
        x, y, width, height = self.WINDOW
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
        return [patch(image, (a-x, b-y, w, h)) for a, b, w, h in self.ROIS]

    def arm_stationary(self):
        self.check()
        baseline = self.recent_frames()[-6:]
        if len(baseline) < 6:
            raise RuntimeError('Insufficient disabled optical baseline')
        self._baseline = [self._patches(pixels) for pixels, _ in baseline]
        self._reference = [np.median(patches, axis=0) for patches in zip(*self._baseline)]
        self._stationary_evidence(self._baseline)

    def _stationary_evidence(self, image_patches):
        max_fixed_px = max_relative_px = 0.0
        min_score = 1.0
        for patches in image_patches:
            matches = [shift(reference, sample) for reference, sample in zip(self._reference, patches)]
            base, desk, *rims = [np.asarray(offset) for offset, _ in matches]
            max_fixed_px = max(max_fixed_px, *(float(np.linalg.norm(offset)) for offset in (base, desk, base-desk)))
            max_relative_px = max(max_relative_px, *(float(np.linalg.norm(rim-ref)) for rim in rims for ref in (base, desk)))
            min_score = min(min_score, *(score for _, score in matches))
        if min_score < .95 or max_fixed_px > .2 or max_relative_px > .15:
            raise RuntimeError('Optical stillness or fixed references could not be confirmed')
        return {'max_fixed_shift_px': max_fixed_px, 'max_rim_relative_shift_px': max_relative_px,
                'min_match_score': min_score}

    def stationary_between(self, start_ns, end_ns):
        """Require at least three fully contained, timely frames in the serial window."""
        self.check()
        frames = [(pixels, m) for pixels, m in self.recent_frames()
                  if start_ns <= m['trigger_monotonic_ns'] <= m['received_monotonic_ns'] <= end_ns]
        triggers = [m['trigger_monotonic_ns'] for _, m in frames]
        if (len(frames) < 3 or triggers[-1] - triggers[0] < 80_000_000
                or max(np.diff([start_ns, *triggers, end_ns])) > self.MAX_FRAME_GAP_NS):
            return None
        evidence = self._stationary_evidence([self._patches(pixels) for pixels, _ in frames])
        return {**evidence, 'frame_indices': [m['capture_index'] for _, m in frames],
                'trigger_monotonic_ns': triggers}
