"""Import accounting, early compatibility feedback, and reversible desktop edits."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.calibration_dataset import dataset_compatibility
from scanner_app.image_import import import_image_records
from scanner_app.import_review_dialog import ImportReviewDialog
from scanner_app.session_review import import_session_selection
import test_image_import as images
import test_work_document as documents


class ImportReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = images.ImageImportTests(); self.fx.setUp(); self.addCleanup(self.fx.doCleanups)

    def wait(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(condition())

    def window(self):
        fx = documents.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        self.addCleanup(fx.tearDown)
        return fx.w

    def test_each_requested_file_has_ordered_status_with_duplicate_and_failure(self):
        before = self.fx.path.read_bytes()
        missing = self.fx.root / 'missing.png'
        result = import_image_records([self.fx.path, missing, self.fx.path])
        self.assertEqual([r['status'] for r in result['items']], ['added', 'rejected', 'duplicate'])
        self.assertEqual(result['items'][0]['serial'], 'CAM-A')
        self.assertEqual(result['items'][0]['size'], '8 × 8')
        self.assertEqual(self.fx.path.read_bytes(), before)

    def test_dialog_filter_copy_has_full_paths_and_reasons_without_changing_rows(self):
        result = import_image_records([self.fx.path, self.fx.root / 'missing.png', self.fx.path])
        original = deepcopy(result['items']); dialog = ImportReviewDialog(result['items'])
        try:
            dialog.status_filter.setCurrentIndex(dialog.status_filter.findData('rejected'))
            dialog.copy_button.click()
            copied = self.app.clipboard().text()
            self.assertIn('missing.png', copied); self.assertNotIn('CAM-A', copied)
            self.assertEqual(len(copied.splitlines()), 2)
            dialog.table.selectRow(1)
            self.assertIn(str(self.fx.root / 'missing.png'), dialog.details.toPlainText())
            self.assertIn('不存在', dialog.details.toPlainText())
            dialog.search.setText('not-matching-anything')
            self.assertFalse(dialog.copy_button.isEnabled())
            self.assertEqual(dialog.details.toPlainText(), '')
            self.assertEqual(result['items'], original)
        finally:
            dialog.close(); dialog.deleteLater()

    def test_compatibility_groups_known_conflicts_and_does_not_claim_unknown_sizes_verified(self):
        record = import_image_records([self.fx.path])['records'][0]
        for changed, expected in ((dict(width=9), '分辨率'), (dict(source='import'), '来源'),
                                  (dict(serial='CAM-B'), '不同相机'), (dict(serial=None), '序列号')):
            check = dataset_compatibility([record, dict(record, **changed)])
            self.assertFalse(check['compatible']); self.assertIn(expected, check['text'])
        unknown = dict(record); unknown.pop('width'); unknown.pop('height')
        self.assertIn('未记录尺寸', dataset_compatibility([unknown])['text'])
        self.assertTrue(dataset_compatibility([record])['compatible'])

    def test_actual_async_import_reports_acceptance_and_concurrent_duplicate(self):
        w = self.window()
        record = import_image_records([self.fx.path])['records'][0]
        # Queue the asynchronous result while the dataset gains the same original.
        w.start_analysis('import', dict(paths=[str(self.fx.path), str(self.fx.root / 'missing.png')], known_hashes=set()))
        w.change_dataset([record], set(), '新采集加入')
        self.wait(lambda: w.analysis is None)
        self.assertEqual([r['status'] for r in w.calibration_import_rows], ['duplicate', 'rejected'])
        self.assertEqual(len(w.calibration_records), 1)
        self.assertTrue(w.import_review_button.isEnabled())
        self.wait(lambda: w.session_catalog.worker is None)

    def test_mixed_dataset_blocks_solve_and_undo_restores_readiness(self):
        w = self.window(); record = import_image_records([self.fx.path])['records'][0]
        records = [dict(record, image_sha256=f'{index:064x}') for index in range(8)]
        w.board_columns.setValue(9); w.board_rows.setValue(6); w.board_square.setValue(10)
        w.change_dataset(records, set(), '加入同一相机图像')
        self.assertTrue(w.calibrate_button.isEnabled())
        mixed = deepcopy(records); mixed[1]['width'] = 16; mixed[2]['serial'] = 'CAM-B'
        w.change_dataset(mixed, set(), '加入不兼容图像')
        self.assertFalse(w.calibrate_button.isEnabled())
        self.assertIn('分辨率', w.dataset_readiness.text()); self.assertIn('不同相机', w.dataset_readiness.text())
        w.undo_dataset()
        self.assertTrue(w.calibrate_button.isEnabled())
        self.wait(lambda: w.session_catalog.worker is None)

    def test_session_batch_failure_marks_valid_rows_withheld_and_work_restore_clears_details(self):
        w = self.window(); saved = w.work_document.snapshot()
        good = self.fx.original
        changed = dict(good, frame_id='not-in-session')
        result = import_session_selection(self.fx.path.parent.parent, [good, changed])
        result.update(mode='append', expected_dataset='unused')
        w.analysis_result('session_import', result)
        self.assertEqual([r['status'] for r in w.calibration_import_rows], ['withheld', 'rejected'])
        self.assertEqual(w.calibration_records, [])
        w.work_document.apply(saved)
        self.assertEqual(w.calibration_import_rows, [])
        self.assertTrue(w.import_review_button.isHidden())
        self.wait(lambda: w.session_catalog.worker is None)


if __name__ == '__main__':
    unittest.main()
