"""Session browsing verifies originals without confusing saved and live state."""
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore
from scanner_app.session_review import read_session, read_session_image, record_description
from scanner_app.session_review_dialog import SessionReviewDialog
from scanner_app.task_control import TaskCancelled


class SessionReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = SessionStore(self.root / 'captures')
        self.records = []
        for value in (20, 100):
            self.records.append(self.store.save(np.full((24, 32), value, np.uint8),
                dict(source='demo', serial='demo_serial', width=32, height=24, pixel_format='Mono8',
                     settings_readback={'ExposureTime': 1200, 'Gain': 2}),
                dict(speed_rpm=100, alarm=0, software_enable=1)))
        self.directory = self.store.directory

    def wait(self, predicate):
        end = time.monotonic() + 4
        while not predicate() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(predicate())

    def dialog(self):
        dialog = SessionReviewDialog(self.directory)
        def cleanup():
            dialog.close(); self.wait(lambda: dialog.worker is None)
        self.addCleanup(cleanup)
        return dialog

    def test_readonly_snapshot_partial_tail_moved_session_and_historical_labels(self):
        manifest = self.directory / 'manifest.jsonl'
        with manifest.open('ab') as stream: stream.write(b'{"pending":')
        before = manifest.read_bytes()
        moved = self.root / 'moved'; self.directory.rename(moved)
        result = read_session(moved)
        self.assertEqual(len(result['records']), 2)
        self.assertTrue(result['interrupted'])
        image = read_session_image(moved, result['records'][0])
        self.assertEqual(float(image['gray'].mean()), 20)
        description = record_description(result['records'][0])
        self.assertIn('历史记录，不是实时状态', description)
        self.assertIn('未与曝光同步', description)
        self.assertIn('1200', description)
        self.assertEqual((moved / 'manifest.jsonl').read_bytes(), before)

    def test_cancelled_index_and_malformed_complete_row_are_not_silently_accepted(self):
        cancel = Event(); cancel.set()
        with self.assertRaises(TaskCancelled): read_session(self.directory, cancel_event=cancel)
        with (self.directory / 'manifest.jsonl').open('ab') as stream: stream.write(b'not_json\n')
        with self.assertRaisesRegex(ValueError, '第 3 行'):
            read_session(self.directory)

    def test_cropped_image_can_be_reviewed_but_not_used_in_reconstruction(self):
        from scanner_app.reconstruction import _read_frame
        record = dict(self.records[0], acquisition_window=dict(offset_px=[3, 0], size_px=[32, 24]))
        self.assertEqual(read_session_image(self.directory, record)['gray'].shape, (24, 32))
        with self.assertRaisesRegex(ValueError, 'acquisition window'):
            _read_frame(record, self.directory, [32, 24], 'demo_serial')

    def test_copied_session_uses_copy_even_when_original_exists(self):
        import shutil
        copied = self.root / 'copied'
        shutil.copytree(self.directory, copied)
        rows = read_session(copied)['records']
        self.assertTrue(Path(rows[0]['image_path']).is_relative_to(copied))
        self.assertEqual(float(read_session_image(copied, rows[0])['gray'].mean()), 20)
        Path(rows[0]['image_path']).unlink()
        with self.assertRaises(FileNotFoundError):
            read_session_image(copied, read_session(copied)['records'][0])
        self.assertTrue(Path(self.records[0]['image_path']).exists())

    def test_browser_navigation_missing_image_and_filter_clear_previous_pixels(self):
        dialog = self.dialog()
        self.wait(lambda: dialog.worker is None)
        self.assertEqual(float(dialog.view.gray.mean()), 20)
        self.assertIn('历史记录', dialog.metadata.toPlainText())
        Path(self.records[1]['image_path']).write_bytes(b'changed')
        dialog.next.click(); self.wait(lambda: dialog.worker is None)
        self.assertIsNone(dialog.view.gray)
        self.assertEqual(dialog.table.item(1, 2).text(), '无法读取')
        self.assertIn('SHA-256', dialog.status.text())
        dialog.previous.click(); self.wait(lambda: dialog.worker is None)
        self.assertEqual(float(dialog.view.gray.mean()), 20)
        dialog.search.setText('no such frame')
        self.assertIsNone(dialog.view.gray)
        self.assertEqual(dialog.metadata.toPlainText(), '')

    def test_search_entered_before_index_completion_does_not_cancel_index(self):
        entered, release = Event(), Event()
        def reading(directory, **kwargs):
            entered.set(); release.wait(2)
            return read_session(directory, **kwargs)
        with patch('scanner_app.session_review_dialog.read_session', side_effect=reading):
            dialog = self.dialog(); self.wait(entered.is_set)
            dialog.search.setText(self.records[1]['frame_id'])
            release.set(); self.wait(lambda: dialog.worker is None)
        self.assertEqual(dialog.selected_index(), 1)
        self.assertEqual(float(dialog.view.gray.mean()), 100)

    def test_late_image_result_cannot_overwrite_latest_selection_or_close(self):
        entered, release = Event(), Event()
        def reading(directory, record, **kwargs):
            if record['frame_id'] == self.records[0]['frame_id']:
                entered.set(); release.wait(2)
            # Deliberately emulate a decoder that returns despite cancellation.
            return read_session_image(directory, record)
        with patch('scanner_app.session_review_dialog.read_session_image', side_effect=reading):
            dialog = self.dialog(); self.wait(entered.is_set)
            dialog.table.selectRow(1); release.set(); self.wait(lambda: dialog.worker is None)
        self.assertEqual(float(dialog.view.gray.mean()), 100)
        entered.clear(); release.clear()
        with patch('scanner_app.session_review_dialog.read_session_image', side_effect=reading):
            dialog.table.selectRow(0); self.wait(entered.is_set)
            dialog.close()
            self.assertIsNotNone(dialog.worker)
            self.assertIsNone(dialog.view.gray)
            release.set(); self.wait(lambda: dialog.worker is None)
        self.assertIsNone(dialog.view.gray)

    def test_clearing_selection_during_read_drops_frame(self):
        entered, release = Event(), Event()
        def reading(directory, record, **kwargs):
            entered.set(); release.wait(2)
            return read_session_image(directory, record)
        with patch('scanner_app.session_review_dialog.read_session_image', side_effect=reading):
            dialog = self.dialog(); self.wait(entered.is_set)
            dialog.table.clearSelection(); release.set(); self.wait(lambda: dialog.worker is None)
        self.assertIsNone(dialog.view.gray)
        self.assertIsNone(dialog.selected_index())


if __name__ == '__main__':
    unittest.main()
