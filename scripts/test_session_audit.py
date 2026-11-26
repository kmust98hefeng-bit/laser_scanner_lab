"""Read-only evidence inspection after incomplete or ambiguous capture writes."""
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
import numpy as np
from PyQt5.QtWidgets import QApplication, QDialog
from scanner_app.core import SessionStore
from scanner_app.session_audit import audit_session
from scanner_app.session_audit_dialog import SessionAuditDialog
from scanner_app.task_control import checkpoint, TaskCancelled


class SessionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.store = SessionStore(self.root)
        self.first = self.save('first'); self.directory = self.store.directory
        self.manifest = self.directory / 'manifest.jsonl'

    def save(self, request):
        return self.store.save(np.full((12, 16), 42, np.uint8),
            dict(source='demo', width=16, height=12, pixel_format='Mono8', capture_intent={'request_id': request}), {})

    def unlisted(self):
        with patch.object(self.store, '_append_manifest', side_effect=SessionStore.UnverifiedIndexWrite('uncertain')):
            with self.assertRaises(SessionStore.UnverifiedIndexWrite): self.save('unconfirmed-request')

    def hashes(self):
        return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.directory.rglob('*') if path.is_file()}

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def test_unconfirmed_files_are_visible_with_request_id_and_no_changes(self):
        self.unlisted(); before = self.hashes(); result = audit_session(self.directory)
        self.assertEqual(result['complete_records'], 1)
        self.assertEqual(sorted(row['status'] for row in result['rows']), ['checked', 'unlisted'])
        row = next(row for row in result['rows'] if row['status'] == 'unlisted')
        self.assertEqual(row['request_id'], 'unconfirmed-request'); self.assertIn('不证明', row['message'])
        self.assertFalse(result['changed']); self.assertEqual(self.hashes(), before)

    def test_missing_image_metadata_and_hash_mismatch_are_reported(self):
        second, third = self.save('second'), self.save('third')
        Path(self.first['image_path']).unlink()
        Path(second['image_path']).with_suffix('.json').unlink()
        Path(third['image_path']).write_bytes(b'changed raw bytes')
        before = self.hashes(); result = audit_session(self.directory)
        self.assertTrue(all(row['status'] == 'failed' for row in result['rows']))
        self.assertTrue(any('SHA256' in row['message'] for row in result['rows']))
        missing = next(row for row in result['rows'] if row.get('request_id') == 'first')
        self.assertEqual(missing['status'], 'failed'); self.assertEqual(before, self.hashes())

    def test_broken_manifest_keeps_inventory_but_does_not_call_files_unlisted(self):
        self.manifest.write_bytes(b'broken\n')
        result = audit_session(self.directory)
        self.assertTrue(result['manifest_error'])
        self.assertEqual(result['rows'][0]['status'], 'unknown')
        self.assertIn('不能判断', result['rows'][0]['message'])

    def test_incomplete_tail_and_concurrent_save_are_explicit(self):
        self.unlisted(); self.manifest.write_bytes(self.manifest.read_bytes() + b'{"frame_id":')
        result = audit_session(self.directory); self.assertTrue(result['interrupted'])
        self.assertEqual(result['complete_records'], 1)
        def progress(*args): (self.directory / 'raw' / 'new.png').write_bytes(b'save in progress')
        result = audit_session(self.directory, on_progress=progress)
        self.assertTrue(result['changed'])

    def test_sidecar_disagreement_and_outside_reference_do_not_pass(self):
        path = Path(self.first['image_path']).with_suffix('.json'); metadata = json.loads(path.read_bytes())
        metadata['width'] += 1; path.write_text(json.dumps(metadata), encoding='utf-8')
        result = audit_session(self.directory)
        self.assertIn('元数据与清单', result['rows'][0]['message'])
        record = dict(self.first, image_relative_path='../outside.png')
        self.manifest.write_text(json.dumps(record) + '\n', encoding='utf-8')
        result = audit_session(self.directory)
        self.assertIn('escapes its session', result['manifest_error'])

    def test_qt_filter_search_copy_and_retry_preserve_prior_result_on_cancel(self):
        self.unlisted(); dialog = SessionAuditDialog(self.directory)
        self.wait(lambda: dialog.worker is None)
        try:
            original = dialog.result_data
            dialog.filter.setCurrentIndex(dialog.filter.findData('unlisted'))
            self.assertEqual(dialog.table.rowCount(), 1); self.assertIn('unconfirmed-request', dialog.details.toPlainText())
            dialog.search.setText('no-match'); self.assertEqual(dialog.table.rowCount(), 0)
            dialog.copy.click(); self.assertEqual(len(json.loads(self.app.clipboard().text())['rows']), 2)
            entered = Event()
            def slow(directory, cancel, progress): entered.set(); cancel.wait(5); checkpoint(cancel)
            with patch('scanner_app.session_audit_dialog.audit_session', side_effect=slow):
                dialog.retry.click(); self.assertTrue(entered.wait(2)); dialog.progress.request_cancel()
                self.wait(lambda: dialog.worker is None)
            self.assertIs(dialog.result_data, original); self.assertIn('已取消', dialog.status.text())
            dialog.search.clear(); dialog.retry.click(); self.wait(lambda: dialog.worker is None)
            self.assertEqual(dialog.table.rowCount(), 1)
        finally: dialog.close(); dialog.deleteLater(); self.app.processEvents()

    def test_close_waits_for_worker_and_suppresses_late_result(self):
        entered, release = Event(), Event(); outcome = audit_session(self.directory)
        def slow(*args): entered.set(); release.wait(5); return outcome
        with patch('scanner_app.session_audit_dialog.audit_session', side_effect=slow):
            dialog = SessionAuditDialog(self.directory); dialog.show(); self.assertTrue(entered.wait(2))
            dialog.close(); self.assertEqual(dialog.pending_done, QDialog.Rejected)
            self.assertFalse(dialog.isEnabled()); release.set(); self.wait(lambda: dialog.worker is None)
        self.assertIsNone(dialog.result_data); self.assertFalse(dialog.isVisible()); dialog.deleteLater()

    def test_capture_shortcut_uses_completed_request_directory(self):
        import test_work_document as fixture
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            w = fx.w
            w.capture_control.last_outcome = dict(session_directory=str(self.directory), success=False, uncertain=True)
            w.refresh_controls(); self.assertFalse(w.capture_audit_button.isHidden())
            with patch.object(w, 'open_session_audit') as show:
                w.capture_audit_button.click(); show.assert_called_once_with(str(self.directory))
                w.capture_control.pending = 'next-request'; w.refresh_controls(); show.reset_mock()
                w.capture_audit_button.click(); show.assert_not_called()
        finally: fx.tearDown()


if __name__ == '__main__': unittest.main()
