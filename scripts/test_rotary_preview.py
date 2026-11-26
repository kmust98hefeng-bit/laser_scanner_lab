"""Geometry preview must bind displayed pixels to the selected angle row."""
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
from PyQt5.QtWidgets import QApplication, QDialog
from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
from scanner_app.rotary_preview import read_rotary_preview


class RotaryPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.root = Path(self.temporary.name)
        self.records = []
        for index in range(3):
            path = self.root / f'frame_{index}.png'
            path.write_bytes(cv2.imencode('.png', np.full((48, 64), 40 + index * 50, np.uint8))[1].tobytes())
            self.records.append(dict(frame_id=f'f{index}', image_path=str(path), image_relative_path=path.name,
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), width=64, height=48,
                source='demo', pixel_format='Mono8'))
        self.manifest = self.root / 'manifest.jsonl'
        self.manifest.write_text('\n'.join(json.dumps(record) for record in self.records), encoding='utf-8')
        self.digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.dialog = RotaryGeometryDialog(self.manifest)

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def tearDown(self):
        self.dialog.reject(); self.wait(lambda: self.dialog.preview_worker is None)
        self.dialog.deleteLater(); self.app.processEvents(); self.temporary.cleanup()

    def select(self, row):
        self.dialog.table.selectRow(row); self.wait(lambda: self.dialog.preview_worker is None)

    def test_preview_matches_selected_row_and_updates_angle_without_reloading(self):
        d = self.dialog; self.select(0)
        self.assertEqual(int(d.preview.gray[0, 0]), 40)
        d.table.item(0, 2).setText('12.123456789')
        self.assertIn('f0 · 角度 12.123456789° · 手动填写', d.preview_identity.text())
        self.assertIsNone(d.preview_worker)
        d.next_frame.click(); self.wait(lambda: d.preview_worker is None)
        self.assertEqual(int(d.preview.gray[0, 0]), 90)
        self.assertIn('f1', d.preview_identity.text())
        d.table.clearSelection(); self.assertIsNone(d.preview.gray)
        self.assertFalse(d.retry_preview.isEnabled())

    def test_corrupt_image_clears_old_view_then_retry_recovers(self):
        d = self.dialog; self.select(0)
        path = Path(self.records[1]['image_path']); original = path.read_bytes(); path.write_bytes(b'changed')
        self.select(1); self.assertIsNone(d.preview.gray)
        self.assertIn('SHA256', d.preview_status.text())
        path.write_bytes(original); d.retry_preview.click(); self.wait(lambda: d.preview_worker is None)
        self.assertEqual(int(d.preview.gray[0, 0]), 90)

    def test_manifest_change_during_image_read_rejects_display(self):
        from scanner_app.image_review import read_bound_image
        def changed(record, cancel_event):
            result = read_bound_image(record, cancel_event)
            self.manifest.write_bytes(self.manifest.read_bytes() + b'\n')
            return result
        with patch('scanner_app.rotary_preview.read_bound_image', side_effect=changed):
            self.select(0)
        self.assertIsNone(self.dialog.preview.gray)
        self.assertIn('清单已变化', self.dialog.preview_status.text())

    def test_fast_switch_discards_late_reply_and_middle_request(self):
        entered, release, calls = Event(), Event(), []
        def slow(manifest, digest, record, cancel_event):
            calls.append(record['frame_id'])
            if record['frame_id'] == 'f0': entered.set(); release.wait(5)
            return read_rotary_preview(manifest, digest, record)  # Return despite cancel to exercise generation guard.
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d = self.dialog; d.table.selectRow(0); self.assertTrue(entered.wait(2))
            d.table.selectRow(1); d.table.selectRow(2); self.assertIsNone(d.preview.gray)
            release.set(); self.wait(lambda: d.preview_worker is None)
        self.assertEqual(calls, ['f0', 'f2']); self.assertEqual(int(d.preview.gray[0, 0]), 140)

    def test_cancel_and_close_wait_for_worker_and_reject_late_display(self):
        entered, release = Event(), Event()
        def slow(manifest, digest, record, cancel_event):
            entered.set(); release.wait(5); return read_rotary_preview(manifest, digest, record)
        d = self.dialog
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.table.selectRow(0); self.assertTrue(entered.wait(2))
            d.cancel_preview.click(); self.assertTrue(d.preview_worker.cancel_event.is_set())
            release.set(); self.wait(lambda: d.preview_worker is None)
        self.assertIsNone(d.preview.gray); self.assertIn('已取消', d.preview_status.text())
        entered.clear(); release.clear(); d.show()
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.retry_preview.click(); self.assertTrue(entered.wait(2))
            d.close(); self.assertEqual(d.pending_done, QDialog.Rejected)
            self.assertFalse(d.isEnabled()); self.assertIsNotNone(d.preview_worker)
            release.set(); self.wait(lambda: d.preview_worker is None)
        self.assertIsNone(d.preview.gray); self.assertFalse(d.isVisible())

    def test_moved_session_uses_only_valid_in_session_fallback(self):
        record = dict(self.records[0], image_path=str(self.root / 'missing' / 'original.png'))
        result = read_rotary_preview(self.manifest, self.digest, record)
        self.assertEqual(int(result['gray'][0, 0]), 40)
        for relative in ('../outside.png', str(self.root / 'frame_0.png')):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                read_rotary_preview(self.manifest, self.digest, dict(record, image_relative_path=relative))
        with self.assertRaises(ValueError):
            read_rotary_preview(self.manifest, self.digest, dict(record, width=63))

    def test_accept_after_save_waits_for_reader_without_losing_result(self):
        entered, release = Event(), Event(); d = self.dialog
        def slow(manifest, digest, record, cancel_event):
            entered.set(); release.wait(5); return read_rotary_preview(manifest, digest, record)
        d.point.setText('0,0,0'); d.direction.setText('0,0,1'); d.reference.setText('0'); d.measurement.setText('synthetic')
        for row in range(3): d.table.item(row, 2).setText(str(row * 30))
        with patch('scanner_app.rotary_preview.read_rotary_preview', side_effect=slow):
            d.table.selectRow(0); self.assertTrue(entered.wait(2))
            with patch('scanner_app.rotary_geometry_dialog.save_rotary_geometry', return_value='saved_geometry.json'):
                d.save()
            self.assertEqual(d.pending_done, QDialog.Accepted)
            d.reject(); self.assertEqual(d.pending_done, QDialog.Accepted)
            release.set(); self.wait(lambda: d.preview_worker is None)
        self.assertEqual(d.result(), QDialog.Accepted); self.assertEqual(d.result_path, 'saved_geometry.json')


if __name__ == '__main__': unittest.main()
