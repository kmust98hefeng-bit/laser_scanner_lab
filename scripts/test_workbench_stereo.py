"""Stereo-specific acquisition, identity, and metric reconstruction regressions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication

from scanner_app.core import SessionStore
from scanner_app.services import CameraWorker
from scanner_app.stereo_data import load_pair, reconstruct
from scanner_app.stereo_page import StereoPage
from solve_stereo_board_stations import iter_pairs


class StereoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_second_open_and_second_capture_unwind_both_devices(self):
        worker = CameraWorker(SessionStore(), lambda: {})
        worker.device_lease = Mock()
        worker.sdk_ready = Mock()
        devices = [dict(index=i, serial=s) for i, s in enumerate(['AA', 'BB'])]
        a, b = Mock(), Mock()
        a.close.return_value = b.close.return_value = []
        b.__enter__ = Mock(side_effect=RuntimeError('open B failed'))
        a.__enter__ = Mock()
        with patch('scanner_app.stereo_rig.enumerate_devices', return_value=(None, devices)), patch(
                'scanner_app.stereo_rig.TriggerCamera', side_effect=[a, b, a, b]):
            with self.assertRaisesRegex(RuntimeError, 'open B'):
                worker.execute('stereo_connect', dict(serials=['AA', 'BB'], exposure=5000))
            a.close.assert_called_once()
            worker.device_lease.release.assert_called_once_with('stereo')
            b.__enter__.side_effect = None
            worker.execute('stereo_connect', dict(serials=['AA', 'BB'], exposure=5000))
            with self.assertRaisesRegex(RuntimeError, '双目'):
                worker.execute('connect', {})
            a.capture.return_value = (bytes(6), dict(width=2, height=3))
            b.capture.side_effect = RuntimeError('frame B timeout')
            with self.assertRaisesRegex(RuntimeError, 'frame B'):
                worker.execute('stereo_read', {})
            self.assertFalse(worker.stereo.devices)
            self.assertEqual(a.close.call_count, 2)
            b.close.assert_called_once()
            self.assertEqual(worker.device_lease.release.call_count, 2)

    def wait_until(self, predicate):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_page_capture_repeat_reload_and_metric_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('scanner_app.stereo_data.ROOT', root):
                worker = CameraWorker(SessionStore(), lambda: {}, demo=True)
                worker.start()
                page = StereoPage(worker, lambda: '')
                page.show()
                try:
                    page.search.click()
                    self.wait_until(lambda: page.choices[1].count() == 2)
                    page.choices[1].setCurrentIndex(0)
                    page.connection.click()
                    self.wait_until(lambda: '不同序列号' in page.status.text())
                    page.choices[1].setCurrentIndex(1)
                    page.corners.setChecked(True)
                    page.connection.click()
                    self.wait_until(lambda: all('88/88' in label.text() for label in page.names))
                    page.role.setCurrentIndex(1)
                    page.save.click()
                    self.wait_until(lambda: page.pair_path is not None)
                    path = page.pair_path
                    self.assertEqual(path.name, 'pose.json')
                    with self.assertRaises(ValueError):
                        list(iter_pairs(path))
                    frames = load_pair(path)
                    serials = [meta['camera']['serial'] for _, meta in frames]
                    self.assertEqual(frames[0][0].shape, (480, 640))
                    camera_files = []
                    for i, serial in enumerate(serials):
                        camera_file = root / f'cam{i}.json'
                        camera_files.append(str(camera_file))
                        camera_file.write_text(json.dumps(dict(serial=serial, source='demo', image_size=[640, 480],
                            camera_matrix=[[600,0,320],[0,600,240],[0,0,1]], distortion=[0]*5)))
                    model = dict(serials=serials, R=np.eye(3).tolist(), t_mm=[-50,0,0],
                                 image_size=[640,480], intrinsics_files=camera_files)
                    model_path = root / 'stereo.json'
                    model_path.write_text(json.dumps(model))
                    page.use_model(model_path)
                    page.refresh()
                    page.build_cloud.click()
                    self.wait_until(lambda: page.output_path.suffix == '.ply')
                    cloud = np.loadtxt(page.output_path, skiprows=8)
                    self.assertEqual(cloud.shape, (88, 3))
                    # The rasterized board is shifted exactly 25 px. Compare
                    # disparities at subpixel tolerance after corner detection.
                    np.testing.assert_allclose(600 * 50 / cloud[:, 2], 25, atol=.25)
                    self.assertAlmostEqual(float(np.median(cloud[:, 2])), 1200, delta=2)
                    page.connection.click()
                    self.wait_until(lambda: not page.connected)
                    frame_path = path.parent / (serials[0] + '_0.png')
                    with frame_path.open('ab') as stream:
                        stream.write(b'corrupt')
                    with self.assertRaisesRegex(ValueError, '哈希'):
                        reconstruct(path, model_path, 'board', root)
                finally:
                    page.set_closing()
                    page.close()
                    worker.shutdown()
                    worker.wait()


if __name__ == '__main__':
    unittest.main()

