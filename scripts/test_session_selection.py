"""Selected session images enter calibration as one verified, cancellable edit."""
from copy import deepcopy
import json
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QDialog
from scanner_app.session_review import import_session_selection
from scanner_app.session_review_dialog import SessionReviewDialog
from scanner_app.image_import import verify_import_identity
from scanner_app.task_control import TaskCancelled
import test_session_review as sessions
import test_work_document as work


class SessionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.fx = sessions.SessionReviewTests(); self.fx.setUpClass(); self.fx.setUp()
        self.app = self.fx.app
        self.directory, self.records = self.fx.directory, self.fx.records
        self.addCleanup(self.fx.doCleanups)

    def wait(self, predicate):
        self.fx.wait(predicate)

    def workbench(self):
        fx = work.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        def finish():
            if fx.w.analysis: fx.w.analysis.cancel_event.set()
            self.wait(lambda: fx.w.analysis is None and fx.w.session_catalog.worker is None)
            fx.tearDown()
        self.addCleanup(finish)
        return fx.w

    def test_selected_import_retains_identity_after_move_and_does_not_modify_originals(self):
        moved = self.fx.root / 'moved'; self.directory.rename(moved)
        before = {path: path.read_bytes() for path in moved.rglob('*') if path.is_file()}
        result = import_session_selection(moved, self.records + [self.records[0]])
        self.assertEqual(result['rejected'], []); self.assertEqual(result['duplicates'], 1)
        self.assertEqual(len(result['records']), 2)
        for record in result['records']:
            self.assertTrue(Path(record['image_path']).is_relative_to(moved))
            self.assertEqual(record['source'], 'demo'); verify_import_identity(record)
        self.assertTrue(all(path.read_bytes() == content for path, content in before.items()))

    def test_changed_manifest_identity_and_missing_sidecar_rejected(self):
        sidecar = Path(self.records[0]['image_path']).with_suffix('.json')
        sidecar.unlink()
        result = import_session_selection(self.directory, self.records)
        self.assertEqual(len(result['rejected']), 1)
        self.assertIn('缺少', result['rejected'][0]['reason'])
        manifest = self.directory / 'manifest.jsonl'
        records = deepcopy(self.records); records[1]['serial'] = 'OTHER'
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
        result = import_session_selection(self.directory, self.records[1:])
        self.assertIn('记录已变化', result['rejected'][0]['reason'])

    def test_manifest_and_sidecar_window_disagreement_is_not_imported(self):
        record = self.records[0]
        manifest = self.directory / 'manifest.jsonl'
        rows = deepcopy(self.records)
        rows[0]['acquisition_window'] = dict(offset_px=[5, 0], size_px=[32, 24])
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        result = import_session_selection(self.directory, [rows[0]])
        self.assertEqual(result['records'], [])
        self.assertIn('元数据与清单记录不一致', result['rejected'][0]['reason'])

    def test_dialog_checkbox_filter_refresh_and_transfer_snapshot(self):
        dialog = SessionReviewDialog(self.directory, allow_selection=True)
        try:
            self.wait(lambda: dialog.worker is None)
            self.assertFalse(dialog.append_button.isEnabled())
            dialog.search.setText(self.records[0]['frame_id']); dialog.pick_visible_button.click()
            dialog.search.setText(self.records[1]['frame_id'])
            self.assertIn('隐藏 1', dialog.pick_summary.text())
            dialog.pick_visible_button.click(); self.assertEqual(dialog.picked_indices(), [0, 1])
            dialog.refresh(); self.wait(lambda: dialog.worker is None)
            self.assertEqual(dialog.picked_indices(), [])
            dialog.pick_visible_button.click(); dialog.append_button.click()
            self.wait(lambda: dialog.worker is None)
            self.assertEqual(dialog.result(), QDialog.Accepted)
            self.assertEqual(dialog.transfer_mode, 'append')
            self.assertEqual([row['frame_id'] for row in dialog.selected_records], [self.records[1]['frame_id']])
        finally:
            dialog.close(); self.wait(lambda: dialog.worker is None); dialog.deleteLater()

    def test_real_dialog_to_worker_append_dedup_replace_and_undo(self):
        w = self.workbench()
        class PickDialog(SessionReviewDialog):
            def exec_(dialog):
                timer = QTimer(dialog)
                def choose():
                    if dialog.records and dialog.worker is None:
                        timer.stop(); dialog.pick_visible_button.click(); dialog.append_button.click()
                timer.timeout.connect(choose); timer.start(5)
                return super().exec_()
        with patch.object(w, 'selected_session', return_value={'directory': str(self.directory)}), \
             patch('scanner_app.session_review_dialog.SessionReviewDialog', PickDialog):
            w.session_to_calibration()
        self.wait(lambda: w.analysis is None)
        self.assertEqual(len(w.calibration_records), 2)
        w.import_session_records(self.directory, self.records, 'append'); self.wait(lambda: w.analysis is None)
        self.assertEqual(len(w.calibration_records), 2)
        self.assertIn('重复 2', w.calibration_import_status.text())
        w.import_session_records(self.directory, self.records[1:], 'replace'); self.wait(lambda: w.analysis is None)
        self.assertEqual(len(w.calibration_records), 1)
        w.undo_dataset(); self.assertEqual(len(w.calibration_records), 2)

    def test_failed_or_cancelled_batch_never_partially_changes_dataset(self):
        w = self.workbench()
        w.change_dataset([self.records[0]], set(), 'initial')
        initial = deepcopy(w.calibration_records)
        path = Path(self.records[1]['image_path']); original = path.read_bytes(); path.write_bytes(b'changed')
        w.import_session_records(self.directory, self.records, 'append'); self.wait(lambda: w.analysis is None)
        self.assertEqual(w.calibration_records, initial)
        self.assertIn('未通过核对', w.calibration_import_status.text())
        path.write_bytes(original)
        entered, release = Event(), Event()
        def slow(*args, **kwargs):
            entered.set(); release.wait(2)
            return import_session_selection(*args, **kwargs)
        with patch('scanner_app.session_review.import_session_selection', side_effect=slow):
            w.import_session_records(self.directory, self.records, 'replace')
            self.wait(entered.is_set); w.analysis.cancel_event.set(); release.set()
            self.wait(lambda: w.analysis is None)
        self.assertEqual(w.calibration_records, initial)
        self.assertIn('取消', w.calibration_import_status.text())

    def test_concurrent_dataset_change_prevents_stale_replace(self):
        w = self.workbench()
        entered, release = Event(), Event()
        def slow(*args, **kwargs):
            entered.set(); release.wait(2)
            return import_session_selection(*args, **kwargs)
        with patch('scanner_app.session_review.import_session_selection', side_effect=slow):
            w.import_session_records(self.directory, self.records[1:], 'replace'); self.wait(entered.is_set)
            w.change_dataset([self.records[0]], set(), 'new capture')
            release.set(); self.wait(lambda: w.analysis is None)
        self.assertEqual(w.calibration_records, [self.records[0]])
        self.assertIn('发生变化', w.calibration_import_status.text())

    def test_selector_does_not_cover_active_motion_controls(self):
        w = self.workbench()
        w.stage_state['busy'] = True
        with patch('scanner_app.session_review_dialog.SessionReviewDialog') as dialog:
            w.session_to_calibration()
        dialog.assert_not_called()
        w.stage_state['busy'] = False


if __name__ == '__main__':
    unittest.main()
