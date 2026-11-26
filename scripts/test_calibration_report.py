"""Frozen calibration review uses actual solver output and preserves prior outcomes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
import test_axis_calibration as axis_fixture
import test_scanner_laser_calibration as laser_fixture
from scanner_app.axis_calibration_page import AxisCalibrationPage
from scanner_app.laser_calibration_page import LaserCalibrationPage
from scanner_app.calibration_report import load_calibration_report
from scanner_app.calibration_report_dialog import CalibrationReportDialog
from scanner_app.task_control import TaskCancelled


class CalibrationReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.axis = axis_fixture.AxisTests(); cls.axis.setUp()
        cls.laser = laser_fixture.LaserCalibrationTests(); cls.laser.setUp()
        cls.reports = {'axis': cls.axis.compute(), 'laser': cls.laser.calibrate()}

    @classmethod
    def tearDownClass(cls):
        cls.axis.doCleanups(); cls.laser.doCleanups()

    def test_actual_reports_review_without_modification_and_relocate_result_path(self):
        for kind, report in self.reports.items():
            path = Path(report['result_path']); original = path.read_bytes()
            moved = path.with_name('relocated_' + path.name); moved.write_bytes(original)
            review = load_calibration_report(moved, kind)
            self.assertEqual(review['report']['result_path'], str(moved.resolve()))
            self.assertEqual(len(review['rows']), 4)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(moved.read_bytes(), original)

    def test_wrong_kind_nonfinite_counts_and_duplicate_identity_rejected(self):
        variants = []
        for kind in ('axis', 'laser'):
            broken = deepcopy(self.reports[kind]); broken['units'] = 'm'; variants.append((kind, broken))
        broken = deepcopy(self.reports['laser']); broken['train']['point_count'] += 1; variants.append(('laser', broken))
        broken = deepcopy(self.reports['axis']); broken['frames'][0]['translation_error_mm'] = float('nan'); variants.append(('axis', broken))
        broken = deepcopy(self.reports['axis']); broken['frames'][0]['frame_id'] = broken['frames'][1]['frame_id']; variants.append(('axis', broken))
        path = self.axis.root / 'invalid.json'
        for kind, broken in variants:
            path.write_text(json.dumps(broken), encoding='utf-8')
            with self.subTest(kind=kind), self.assertRaises(ValueError): load_calibration_report(path, kind)
        with self.assertRaises(ValueError): load_calibration_report(self.reports['axis']['result_path'], 'laser')

    def test_sort_filter_keep_original_row_identity_and_full_frame_identifiers(self):
        review = load_calibration_report(self.reports['laser']['result_path'], 'laser')
        dialog = CalibrationReportDialog(review)
        try:
            dialog.table.sortItems(4, Qt.AscendingOrder)
            values = [dialog.table.item(row, 4).data(Qt.DisplayRole) for row in range(4)]
            self.assertEqual(values, sorted(values))
            dialog.filter.setCurrentIndex(2)
            visible = [i for i in range(4) if not dialog.table.isRowHidden(i)]
            self.assertEqual(len(visible), 1)
            original_index = dialog.table.item(visible[0], 0).data(Qt.UserRole)
            self.assertEqual(review['rows'][original_index]['role'], 'holdout')
            self.assertIn(review['rows'][original_index]['off_frame_id'], dialog.details.toPlainText())
        finally:
            dialog.close()

    def test_load_existing_report_keeps_success_on_invalid_load_and_no_solve_signal(self):
        for kind, page_type in (('axis', AxisCalibrationPage), ('laser', LaserCalibrationPage)):
            page = page_type()
            try:
                completed = []
                if kind == 'laser': page.completed.connect(completed.append)
                self.assertTrue(page.load_report_path(self.reports[kind]['result_path']))
                previous = page.result
                self.assertIn('未重新求解', page.status.text())
                wrong_kind = 'laser' if kind == 'axis' else 'axis'
                self.assertFalse(page.load_report_path(self.reports[wrong_kind]['result_path']))
                self.assertIs(page.result, previous)
                self.assertEqual(completed, [])
                if kind == 'laser':
                    emitted = []; page.use_in_reconstruction.connect(emitted.append); page.use_button.click()
                    self.assertEqual(emitted[0]['result_path'], previous['result_path'])
            finally:
                page.close()

    def test_axis_failed_and_cancelled_recompute_preserves_success_summary(self):
        page = AxisCalibrationPage()
        try:
            page.manifest.set_path(self.axis.manifest); page.load_frames()
            for row in range(page.table.rowCount()): page.table.item(row, 1).setText(str(row * 20))
            page.load_report_path(self.reports['axis']['result_path'])
            previous, summary = page.result, page.result_summary.text()
            for outcome in ('failure', 'cancel'):
                def processing(**kwargs):
                    if outcome == 'failure': raise ValueError('bad new input')
                    if not kwargs['cancel_event'].wait(2): raise AssertionError('cancel not received')
                    raise TaskCancelled()
                with patch('scanner_app.axis_calibration.run_axis_calibration', side_effect=processing):
                    page.run_button.click()
                    if outcome == 'cancel': page.progress.cancel_button.click()
                    deadline = time.monotonic() + 3
                    while page.is_running() and time.monotonic() < deadline:
                        self.app.processEvents(); time.sleep(.01)
                    self.assertFalse(page.is_running())
                    self.assertIs(page.result, previous)
                    self.assertEqual(page.result_summary.text(), summary)
                    self.assertIn('保留上一次', page.status.text())
        finally:
            page.close()


if __name__ == '__main__':
    unittest.main()
