"""Offline checks for workbench camera failures and parameter rollback."""
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

from scanner_app.services import CameraWorker


class Camera:
    def __init__(self):
        self.current = {"ExposureTime": 2200.0, "Gain": 1.0}
        self.settings = {"ExposureTime": 2000.0, "Gain": 0.0}
        self.cam = self
        self.writes = []
        self.rejected = set()
        self.close = Mock(return_value=[])
        self.capture = Mock(side_effect=self.frame)

    def MV_CC_SetFloatValue(self, key, value):
        self.writes.append((key, value))
        if (key, value) in self.rejected:
            return 1
        self.current[key] = value
        return 0

    def MV_CC_GetFloatValue(self, key, value):
        value.fCurValue = self.current[key]
        return 0

    def frame(self, timeout_ms):
        return b"\x01\x02\x03\x04", {
            "width": 2, "height": 2, "pixel_format": "Mono8", "frame_number": 1,
            "settings_readback": self.settings.copy(),
        }


class CameraWorkerTests(unittest.TestCase):
    def setUp(self):
        self.sessions = Mock()
        self.camera = Camera()
        self.sdk_api = SimpleNamespace(MV_CC_Finalize=Mock(return_value=0))
        self.worker = CameraWorker(self.sessions, lambda: {})
        self.worker.sdk = SimpleNamespace(MVCC_FLOATVALUE=SimpleNamespace, MvCamera=self.sdk_api)
        self.worker.camera = self.camera
        self.worker.connected = True
        self.worker.record_failure = Mock()
        self.states = []
        self.worker.state.connect(self.states.append)

    def test_link_loss_stops_preview_after_one_failure_and_releases_handle(self):
        self.worker.live = True
        self.worker.latest = object()
        self.camera.capture.side_effect = OSError("link lost")
        self.worker.state.connect(lambda state: self.worker.shutdown() if state["error"] else None)
        self.worker.run()
        failure = next(state for state in self.states if state["error"])
        self.assertFalse(failure["connected"])
        self.assertFalse(failure["live"])
        self.assertFalse(failure["frame_available"])
        self.assertIn("重新连接", failure["error"])
        self.camera.capture.assert_called_once()
        self.camera.close.assert_called_once()
        self.sdk_api.MV_CC_Finalize.assert_called_once()

    def test_manual_capture_link_failure_never_saves_a_previous_frame(self):
        self.worker.latest = object()
        self.camera.capture.side_effect = RuntimeError("GetImageBuffer")
        with self.assertRaisesRegex(RuntimeError, "重新连接"):
            self.worker.execute("capture", {})
        self.sessions.save.assert_not_called()
        self.assertIsNone(self.worker.latest)
        self.assertIsNone(self.worker.camera)

    def test_disk_failure_leaves_camera_available_and_long_exposure_uses_larger_timeout(self):
        self.worker.exposure = 1000000
        self.sessions.save.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            self.worker.execute("capture", {})
        self.camera.capture.assert_called_once_with(timeout_ms=1500)
        self.camera.close.assert_not_called()
        self.assertTrue(self.worker.connected)
        self.assertTrue(self.states[-1]["frame_available"])

    def test_partial_write_restores_live_previous_parameters_and_metadata(self):
        self.camera.rejected.add(("Gain", 8.0))
        with self.assertRaisesRegex(RuntimeError, "已恢复并核对"):
            self.worker.set_camera_parameters(3000, 8)
        self.assertEqual(self.camera.writes, [
            ("ExposureTime", 3000.0), ("Gain", 8.0), ("ExposureTime", 2200.0), ("Gain", 1.0),
        ])
        self.assertEqual(self.camera.settings, {"ExposureTime": 2200.0, "Gain": 1.0})
        self.assertEqual((self.worker.exposure, self.worker.gain), (2200.0, 1.0))
        self.assertTrue(self.worker.connected)

    def test_unverified_rollback_releases_handle_before_next_frame(self):
        self.camera.rejected.update({("Gain", 8.0), ("ExposureTime", 2200.0)})
        with self.assertRaisesRegex(RuntimeError, "无法确认原值已恢复"):
            self.worker.set_camera_parameters(3000, 8)
        self.assertIn(("Gain", 1.0), self.camera.writes)
        self.assertFalse(self.worker.connected)
        self.camera.close.assert_called_once()
        self.camera.capture.assert_not_called()

    def test_failed_initialize_can_retry_and_shutdown_attempts_finalize_after_close_error(self):
        self.worker.sdk = None
        self.sdk_api.MV_CC_Initialize = Mock(side_effect=[1, 0])
        sdk = SimpleNamespace(MvCamera=self.sdk_api)
        with patch("hikrobot_capture.load_sdk", return_value=sdk) as load:
            with self.assertRaisesRegex(RuntimeError, "Initialize"):
                self.worker.sdk_ready()
            self.assertIsNone(self.worker.sdk)
            self.worker.sdk_ready()
        self.assertEqual(load.call_count, 2)
        self.camera.close.return_value = ["MV_CC_DestroyHandle failed"]
        self.worker.shutdown()
        self.worker.run()
        self.assertFalse(self.worker.connected)
        self.assertIsNone(self.worker.camera)
        self.assertIn("DestroyHandle", self.states[-1]["error"])
        self.sdk_api.MV_CC_Finalize.assert_called_once()


class CameraPreviewTests(unittest.TestCase):
    def test_disconnect_clears_live_frame_but_saved_review_survives(self):
        from scanner_app.window import Workbench

        self.app = QApplication.instance() or QApplication([])
        with patch.object(CameraWorker, "start"), patch("scanner_app.services.StageWorker.start"):
            window = Workbench(True)
        try:
            gray = np.full((2, 2), 100, dtype=np.uint8)
            metadata = {"width": 2, "height": 2, "frame_number": 1, "statistics": {
                "mean": 100, "saturated_pct": 0, "histogram": [0] * 256,
            }}
            window.on_camera_state({"connected": True, "live": True})
            window.on_frame(gray, metadata)
            window.on_camera_state({"connected": False, "live": False, "error": "测试掉线"})
            self.assertIsNone(window.current_gray)
            self.assertIsNone(window.canvas.image)
            self.assertIn("异常", window.camera_badge.text())
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "frame.png"
                path.write_bytes(cv2.imencode(".png", gray)[1].tobytes())
                import hashlib, time
                window.view_record({"image_path": str(path), "frame_id": "saved", "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                deadline = time.monotonic() + 5
                while window.image_review.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(); time.sleep(.005)
                self.assertIsNone(window.image_review.worker)
                window.on_camera_state({"connected": False, "live": False, "error": None})
                self.assertEqual(window.current_metadata["frame_id"], "saved")
                self.assertIsNotNone(window.canvas.image)
                self.assertTrue(window.detect_button.isEnabled())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
