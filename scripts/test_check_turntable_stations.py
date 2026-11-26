import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import check_turntable_short_start as optical
import check_turntable_stations as stations


class RoundTripTests(unittest.TestCase):
    def poses(self, outbound_angle):
        frames = []
        for name, angle in zip(('start', 'turn', 'return'), (0, outbound_angle, 0)):
            matrix = Rotation.from_euler('z', angle, degrees=True).as_matrix().tolist()
            for index in range(3):
                frames.append({'path': str(Path(name) / f'{index}.png'),
                               'board_to_camera_rotation': matrix,
                               'board_origin_in_camera_mm': [0, 0, 100],
                               'pose_ambiguous': False})
        return {'status': 'complete', 'board': {'square_mm': 10}, 'frames': frames}

    def test_round_trip_sign_comes_from_independent_axis(self):
        names = ['start', 'turn', 'return']
        with self.assertRaisesRegex(ValueError, 'independently measured'):
            stations.check_stations(self.poses(-5), names, .1, round_trip=True)
        with patch.object(stations, 'fixed_reference_evidence',
                          return_value={'fixed_references_pass': True}):
            for outbound, expected in ((5, 'optical_pass'), (-5, 'optical_fail')):
                result = stations.check_stations(self.poses(outbound), names, .1, round_trip=True,
                                                 axis_normal_camera=[0, 0, -1])
                self.assertEqual(result['status'], expected)

    def test_round_trip_rejects_reused_or_out_of_order_timestamp(self):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f'{index}.png' for index in range(3)]
            for path, trigger in zip(paths, (10, 20, 15)):
                path.write_bytes(b'frame')
                path.with_suffix('.json').write_text(json.dumps({
                    'image_sha256': hashlib.sha256(b'frame').hexdigest(),
                    'trigger_monotonic_ns': trigger, 'camera': {'serial': 'camera'},
                }), encoding='utf-8')
            with (patch.object(optical.cv2, 'imdecode', return_value=np.zeros((1, 1))),
                  patch.object(optical, 'patch'), patch.object(optical, 'shift', return_value=([0, 0], 1.0))):
                self.assertTrue(optical.fixed_reference_evidence(paths[:2], ordered_capture=True)
                                ['fixed_references_pass'])
                with self.assertRaisesRegex(ValueError, 'out of time order'):
                    optical.fixed_reference_evidence(paths, ordered_capture=True)


if __name__ == '__main__':
    unittest.main()
