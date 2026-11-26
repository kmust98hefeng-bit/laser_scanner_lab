"""Catalog responsiveness, corrupt-record visibility and stable selection."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore
from scanner_app.session_catalog import list_sessions
from scanner_app.task_control import TaskCancelled
from scanner_app.window import Workbench


class SessionCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = SessionStore(self.root / 'captures')
        self.store.new('hardware', title='part alpha')
        self.record = self.store.save(np.ones((8, 8), np.uint8), {'source': 'hardware'}, {})
        self.hardware = self.store.directory
        self.store.new('demo', title='part beta')
        self.demo = self.store.directory

    def wait(self, predicate):
        end = time.monotonic() + 4
        while not predicate() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(predicate())

    def window(self):
        with patch('scanner_app.window.CameraWorker.start'), patch('scanner_app.window.StageWorker.start'), \
                patch('scanner_app.session_catalog_ui.SessionCatalogController.refresh'):
            window = Workbench(False, persist_work=False)
        window.sessions = self.store
        def cleanup():
            window.close()
            self.wait(lambda: not window.background_work_running())
            self.app.processEvents()
        self.addCleanup(cleanup)
        return window

    def test_corrupt_header_and_bad_manifest_remain_visible_without_modification(self):
        header = self.demo / 'session.json'; header.write_bytes(b'bad header')
        manifest = self.hardware / 'manifest.jsonl'
        with manifest.open('ab') as stream:
            stream.write(b'not json\n')
        original = manifest.read_bytes()
        items = list_sessions(self.store.root)
        self.assertEqual(len(items), 2)
        broken = next(row for row in items if row['directory'] == str(self.demo))
        self.assertEqual(broken['source'], 'unknown')
        self.assertIn('会话头', broken['catalog_error'])
        hardware = next(row for row in items if row['directory'] == str(self.hardware))
        self.assertEqual(hardware['frames'], 1)
        self.assertIn('第 2 行', hardware['catalog_error'])
        self.assertEqual(manifest.read_bytes(), original)

    def test_incomplete_tail_counts_only_complete_rows_and_missing_header_is_visible(self):
        manifest = self.hardware / 'manifest.jsonl'
        with manifest.open('ab') as stream:
            stream.write(b'{"frame_id":')
        (self.hardware / 'session.json').unlink()
        row = next(row for row in list_sessions(self.store.root) if row['directory'] == str(self.hardware))
        self.assertTrue(row['manifest_interrupted'])
        self.assertEqual(row['frames'], 1)
        self.assertTrue(row['catalog_error'])

    def test_cache_avoids_reopening_unchanged_files_but_new_capture_is_visible(self):
        cache = {}
        before = list_sessions(self.store.root, cache=cache)
        with patch('scanner_app.session_catalog.Path.open', side_effect=AssertionError('unchanged files reread')):
            self.assertEqual(list_sessions(self.store.root, cache=cache), before)
        self.store.save(np.ones((8, 8), np.uint8), {'source': 'demo'}, {})
        after = list_sessions(self.store.root, cache=cache)
        self.assertEqual(next(row for row in after if row['directory'] == str(self.demo))['frames'], 1)

    def test_catalog_does_not_wait_for_acquisition_lock_and_cancellation_propagates(self):
        finished = Event()
        with self.store.lock:
            thread = Thread(target=lambda: (self.store.sessions(), finished.set()), daemon=True)
            thread.start()
            completed = finished.wait(2)
        thread.join(2)
        self.assertTrue(completed)
        cancel = Event(); cancel.set()
        with self.assertRaises(TaskCancelled):
            list_sessions(self.store.root, cancel_event=cancel)

    def test_sort_filter_and_refresh_preserve_directory_identity(self):
        window = self.window()
        window.refresh_sessions(); self.wait(lambda: window.session_catalog.worker is None)
        window.session_table.sortItems(2, Qt.DescendingOrder)
        window.session_table.selectRow(0)
        self.assertEqual(window.selected_session()['directory'], str(self.hardware))
        window.refresh_sessions(); self.wait(lambda: window.session_catalog.worker is None)
        self.assertEqual(window.selected_session()['directory'], str(self.hardware))
        with patch('scanner_app.window.QDesktopServices.openUrl', return_value=True) as opened:
            window.open_selected_session()
            self.assertEqual(opened.call_args.args[0].toLocalFile(), str(self.hardware).replace('\\', '/'))
        window.session_search.setText('BETA')
        self.assertEqual(window.session_table.rowCount(), 1)
        self.assertIsNone(window.selected_session())
        window.session_table.selectRow(0)
        self.assertEqual(window.selected_session()['directory'], str(self.demo))
        window.session_source.setCurrentIndex(window.session_source.findData('hardware'))
        self.assertEqual(window.session_table.rowCount(), 0)
        self.assertIsNone(window.selected_session())

    def test_requests_coalesce_and_ui_events_continue_while_catalog_is_blocked(self):
        window = self.window()
        entered, release, heartbeat = Event(), Event(), Event()
        calls = []
        def listing(root, **kwargs):
            calls.append(str(root)); entered.set()
            if len(calls) == 1:
                while not release.wait(.01):
                    if kwargs['cancel_event'].is_set():
                        raise TaskCancelled()
            return list_sessions(root)
        with patch('scanner_app.session_catalog_ui.list_sessions', side_effect=listing):
            try:
                window.refresh_sessions(); self.wait(entered.is_set)
                for _ in range(10):
                    window.refresh_sessions()
                QTimer.singleShot(0, heartbeat.set)
                self.wait(heartbeat.is_set)
                self.assertIsNotNone(window.session_catalog.worker)
                self.assertEqual(len(calls), 1)
            finally:
                release.set()
            self.wait(lambda: window.session_catalog.worker is None)
        self.assertEqual(len(calls), 2)

    def test_changed_root_discards_old_result_and_close_cancels_active_scan(self):
        window = self.window()
        entered, release = Event(), Event()
        def listing(root, **kwargs):
            entered.set()
            while not release.wait(.005):
                if kwargs['cancel_event'].is_set():
                    raise TaskCancelled()
            return list_sessions(root)
        with patch('scanner_app.session_catalog_ui.list_sessions', side_effect=listing):
            window.refresh_sessions(); self.wait(entered.is_set)
            new_root = self.root / 'empty'; new_root.mkdir()
            window.sessions.root = new_root
            window.refresh_sessions(); release.set()
            self.wait(lambda: window.session_catalog.worker is None)
            self.assertEqual(window.session_items, [])
            release.clear(); entered.clear()
            window.refresh_sessions(); self.wait(entered.is_set)
            window.close(); self.wait(lambda: not window.background_work_running())
        self.assertTrue(window.closing)


if __name__ == '__main__':
    unittest.main()
