"""Dual original previews remain responsive and never display the wrong selected frame."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QDialog
from scanner_app.laser_calibration_page import PairingDialog
from scanner_app.rotary_preview import read_rotary_preview


class PairingPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.records = {}
        for index in range(4):
            path = self.root / f'frame_{index}.png'
            path.write_bytes(cv2.imencode('.png', np.full((48, 64), 40 + index * 50, np.uint8))[1].tobytes())
            key = f'f{index}'
            self.records[key] = dict(frame_id=key, image_path=str(path), image_relative_path=path.name,
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), width=64, height=48,
                source='demo', pixel_format='Mono8')
        self.manifest = self.root / 'manifest.jsonl'
        self.manifest.write_text('\n'.join(json.dumps(r) for r in self.records.values()), encoding='utf-8')
        self.dialog = PairingDialog(self.manifest, self.records, None)
        self.release = Event()

    def wait(self, predicate=None):
        predicate = predicate or (lambda: all(p.worker is None for p in self.dialog.previews))
        end = time.monotonic() + 5
        while not predicate() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def tearDown(self):
        self.release.set(); self.dialog.reject(); self.wait()
        self.dialog.deleteLater(); self.app.processEvents(); self.temp.cleanup()

    def test_independent_images_zoom_and_pixel_data_leave_originals_unchanged(self):
        before = {p: p.read_bytes() for p in self.root.glob('*.png')}
        d = self.dialog; d.show()
        d.frame_choices[0].setCurrentIndex(0); d.frame_choices[1].setCurrentIndex(1); self.wait()
        self.assertEqual([int(p.canvas.gray[0, 0]) for p in d.previews], [40, 90])
        self.assertFalse(d.stationary.isChecked()); self.assertFalse(d.add_button.isEnabled())
        d.previews[0].controls.native_button.click()
        self.assertIsNotNone(d.previews[1].canvas.gray)
        self.assertIn('f0', d.previews[0].status.text()); self.assertIn('f1', d.previews[1].status.text())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.glob('*.png')})

    def test_rapid_selection_ignores_late_result_and_other_side_remains_responsive(self):
        entered, responsive = Event(), []
        def slow(manifest, digest, record, cancel):
            if record['frame_id'] == 'f0': entered.set(); self.release.wait(4)
            return read_rotary_preview(manifest, digest, record, Event())  # late uncancellable result
        d = self.dialog
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.frame_choices[0].setCurrentIndex(0); self.assertTrue(entered.wait(2))
            d.frame_choices[0].setCurrentIndex(2); d.frame_choices[0].setCurrentIndex(3)
            d.frame_choices[1].setCurrentIndex(1)
            QTimer.singleShot(0, lambda: responsive.append(True))
            self.wait(lambda: d.previews[1].canvas.gray is not None)
            self.assertTrue(responsive); self.assertIsNone(d.previews[0].canvas.gray)
            self.release.set(); self.wait()
        self.assertEqual(int(d.previews[0].canvas.gray[0, 0]), 190)
        self.assertEqual(int(d.previews[1].canvas.gray[0, 0]), 90)

    def test_failed_hash_and_changed_manifest_clear_view_and_retry_recovers(self):
        d = self.dialog; view = d.previews[0]
        d.frame_choices[0].setCurrentIndex(0); self.wait()
        path = Path(self.records['f0']['image_path']); original = path.read_bytes()
        path.write_bytes(b'corrupt'); view.retry.click(); self.wait()
        self.assertIsNone(view.canvas.gray); self.assertIn('SHA256', view.status.text())
        path.write_bytes(original); view.retry.click(); self.wait()
        self.assertIsNotNone(view.canvas.gray)
        self.manifest.write_bytes(self.manifest.read_bytes() + b'\n')
        view.retry.click(); self.wait()
        self.assertIsNone(view.canvas.gray); self.assertIn('采集清单已变化', view.status.text())

    def test_cancel_then_retry_keeps_pairing_inputs(self):
        entered = Event(); d = self.dialog
        def slow(*args):
            entered.set(); self.release.wait(4); return read_rotary_preview(*args)
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.frame_choices[0].setCurrentIndex(0); self.assertTrue(entered.wait(2))
            d.previews[0].cancel.click(); self.release.set(); self.wait()
        self.assertIsNone(d.previews[0].canvas.gray)
        self.assertIn('已取消', d.previews[0].status.text())
        self.assertEqual(d.frame_choices[0].currentData(), 'f0')
        d.previews[0].retry.click(); self.wait(); self.assertIsNotNone(d.previews[0].canvas.gray)

    def test_save_waits_for_reader_and_preserves_first_exit_result(self):
        entered = Event(); d = self.dialog; d.show()
        def slow(*args):
            entered.set(); self.release.wait(4); return read_rotary_preview(*args)
        d.columns.setValue(7); d.rows.setValue(5); d.square.setValue(10.)
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.frame_choices[0].setCurrentIndex(0); self.assertTrue(entered.wait(2))
            d.confirm_save(); d.reject()
            self.assertTrue(d.isVisible()); self.assertIsNotNone(d.payload)
            self.assertFalse(d.isEnabled()); self.release.set(); self.wait()
        self.assertEqual(d.result(), QDialog.Accepted); self.assertFalse(d.isVisible())

    def test_close_waits_for_both_readers_without_accepting_draft(self):
        d = self.dialog; d.show(); entered = [Event(), Event()]
        def slow(manifest, digest, record, cancel):
            entered[int(record['frame_id'][-1])].set(); self.release.wait(4)
            return read_rotary_preview(manifest, digest, record, cancel)
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            for i in range(2): d.frame_choices[i].setCurrentIndex(i)
            self.assertTrue(all(e.wait(2) for e in entered))
            d.close(); self.assertTrue(d.isVisible()); self.assertFalse(d.isEnabled())
            self.release.set(); self.wait()
        self.assertFalse(d.isVisible()); self.assertEqual(d.result(), QDialog.Rejected); self.assertIsNone(d.payload)
