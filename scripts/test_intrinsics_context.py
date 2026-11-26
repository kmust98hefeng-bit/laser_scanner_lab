"""Existing calibration reports remain explicit when inputs or processing outcomes change."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch

from scanner_app.intrinsics_context import compare_selection, report_selection
from scanner_app.task_control import checkpoint
import test_work_document as fixtures


def sample_report(root):
    records = []
    for index in range(10):
        path = root / f'input_{index}.png'; path.write_bytes(f'fixture image {index}'.encode())
        records.append(dict(image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            source='hardware', serial='CAM', width=640, height=480))
    identities = [dict(path=row['image_path'], sha256=row['image_sha256']) for row in records]
    report = dict(source='hardware', serial='CAM', model='OpenCV pinhole + Brown distortion',
        image_size=[640, 480], camera_matrix=[[700., 0, 320], [0, 705., 240], [0, 0, 1]], distortion=[0.] * 5,
        board=dict(inner_columns=9, inner_rows=6, square_mm=10.), rms_reprojection_px=.2,
        used_images=identities[:8], per_image_rms_px=[.2] * 8,
        holdout=dict(selected=1, evaluated=1, images=[dict(identities[8], rms_reprojection_px=.3)], rms_reprojection_px=.3),
        rejected_images=[dict(identities[9], role='fit', reason='target_not_detected')], rejected_corner_detection=1)
    path = root / 'intrinsics.json'; path.write_text(json.dumps(report), encoding='utf-8')
    report['result_path'] = str(path)
    report['viewer_report_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return records, report


class IntrinsicsContextTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.WorkDocumentTests(); self.fixture.setUpClass(); self.fixture.setUp()
        self.w, self.root = self.fixture.w, self.fixture.root
        self.records, self.report = sample_report(self.root)
        self.holdout = {self.records[8]['image_sha256']}
        self.w.board_columns.setValue(9); self.w.board_rows.setValue(6); self.w.board_square.setValue(10)
        self.w.change_dataset(self.records, self.holdout, 'import fixture')
        self.w.analysis_result('calibrate', self.report)

    def tearDown(self):
        if self.w.analysis:
            self.w.analysis.cancel_event.set(); self.w.analysis.wait(4000); self.fixture.app.processEvents()
        deadline = time.monotonic() + 5
        while self.w.session_catalog.worker is not None and time.monotonic() < deadline:
            self.fixture.app.processEvents(); time.sleep(.01)
        self.fixture.tearDown()

    def wait(self):
        deadline = time.monotonic() + 5
        while self.w.analysis is not None and time.monotonic() < deadline:
            self.fixture.app.processEvents(); time.sleep(.01)
        self.assertIsNone(self.w.analysis)

    def compare(self, report=None, records=None, held=None, target='checkerboard', pitch=10.):
        return compare_selection(report if report is not None else self.report,
            self.records if records is None else records, self.holdout if held is None else held,
            target, 9, 6, pitch)

    def test_complete_selection_includes_rejected_and_metadata_but_not_file_location(self):
        self.assertEqual(self.compare()[0], 'matching')
        moved = deepcopy(self.records); moved[0]['image_path'] = str(self.root / 'relocated.png')
        self.assertEqual(self.compare(records=moved)[0], 'matching')
        self.assertIn('移出 1 张', self.compare(records=self.records[:-1])[1])
        changed = deepcopy(self.records)
        changed[0]['capture_metadata'] = dict(path='metadata.json', sha256='a' * 64)
        self.assertIn('元数据变化', self.compare(records=changed)[1])
        self.assertIn('用途变化', self.compare(held=set())[1])

    def test_board_target_identity_and_legacy_missing_records_are_explicit(self):
        self.assertIn('靶标规格变化', self.compare(pitch=12)[1])
        self.assertEqual(self.compare(target='symmetric_circle_grid')[0], 'changed')
        changed = deepcopy(self.records); changed[0]['serial'] = 'OTHER'
        self.assertIn('相机或来源变化', self.compare(records=changed)[1])
        legacy = deepcopy(self.report); legacy.pop('rejected_images')
        self.assertEqual(self.compare(report=legacy)[0], 'unknown')
        self.assertEqual(self.compare(records=[])[0], 'no_dataset')
        circle = deepcopy(self.report); circle['board'] = dict(type='symmetric_circle_grid', columns=9, rows=6, pitch_mm=10.)
        self.assertEqual(self.compare(report=circle, target='symmetric_circle_grid')[0], 'matching')

    def test_edit_and_undo_restore_input_relation_without_losing_successful_summary(self):
        summary = self.w.calibration_result.toPlainText()
        self.assertEqual(self.w.intrinsics_context_state, 'matching')
        self.w.change_dataset(self.records, set(), 'roles')
        self.assertEqual(self.w.intrinsics_context_state, 'changed')
        self.assertEqual(self.w.use_intrinsics_button.text(), '使用已有内参')
        self.w.dataset_undo_button.click()
        self.assertEqual(self.w.intrinsics_context_state, 'matching')
        self.w.board_square.setValue(12)
        self.assertEqual(self.w.intrinsics_context_state, 'changed')
        self.assertEqual(self.w.calibration_result.toPlainText(), summary)

    def test_real_worker_failure_and_cancel_keep_previous_report_and_reenable_report_actions(self):
        summary = self.w.calibration_result.toPlainText()
        for cancel in (False, True):
            entered, release = Event(), Event()
            def operation(**kwargs):
                entered.set(); release.wait(3)
                if cancel: checkpoint(kwargs['cancel_event'])
                raise ValueError('synthetic solver failure')
            with patch('scanner_app.services.calibrate_intrinsics', side_effect=operation):
                self.w.calibrate_button.click()
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.w.calibration_result.toPlainText(), summary)
                self.assertFalse(self.w.use_intrinsics_button.isEnabled())
                if cancel: self.w.analysis.cancel_event.set()
                release.set(); self.wait()
            self.assertIs(self.w.last_calibration, self.report)
            self.assertEqual(self.w.calibration_result.toPlainText(), summary)
            self.assertIn('取消' if cancel else '失败', self.w.intrinsics_task_status.text())
            self.assertTrue(self.w.open_intrinsics_button.isEnabled())
            self.assertTrue(self.w.use_intrinsics_button.isEnabled())

    def test_returned_result_after_dataset_grows_is_labeled_as_existing_result(self):
        entered, release = Event(), Event()
        def operation(**kwargs):
            entered.set(); release.wait(3); return deepcopy(self.report)
        with patch('scanner_app.services.calibrate_intrinsics', side_effect=operation):
            self.w.calibrate_button.click(); self.assertTrue(entered.wait(2))
            fresh = dict(self.records[0], image_sha256='f' * 64, image_path=str(self.root / 'new.png'))
            self.w.change_dataset(self.records + [fresh], self.holdout, 'new capture')
            release.set(); self.wait()
        self.assertEqual(self.w.intrinsics_context_state, 'changed')
        self.assertIn('新增 1 张', self.w.intrinsics_context_label.text())
        self.assertEqual(self.w.use_intrinsics_button.text(), '使用已有内参')

    def test_changed_report_cannot_silently_feed_laser_and_reload_restores_explicit_use(self):
        path = Path(self.report['result_path'])
        original = path.read_bytes()
        path.write_bytes(original + b' ')
        self.w.intrinsics_to_laser()
        self.assertFalse(self.w.use_intrinsics_button.isEnabled())
        self.assertEqual(self.w.laser_calibration_page.pickers['intrinsics_path'].field.text(), '')
        self.assertIn('已改变', self.w.intrinsics_task_status.text())
        with patch('scanner_app.intrinsics_review_dialog.IntrinsicsReviewDialog'):
            self.w.show_intrinsics_report(path, use_as_current=True)
        self.assertTrue(self.w.use_intrinsics_button.isEnabled())
        self.w.intrinsics_to_laser()
        self.assertEqual(self.w.laser_calibration_page.pickers['intrinsics_path'].field.text(), str(path))
        self.w.use_axis_intrinsics_button.click()
        self.assertEqual(self.w.calibration_tabs.currentIndex(), 2)
        axis = self.w.axis_calibration_page
        self.assertEqual(axis.intrinsics.field.text(), str(path))
        self.assertEqual(axis.intrinsics_binding.expected_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertIn('未记录求解组', axis.intrinsics_binding.text())

    def test_report_changed_before_worker_handoff_is_not_presented_as_solver_output(self):
        def operation(**kwargs):
            path = Path(self.report['result_path'])
            changed = json.loads(path.read_bytes()); changed['camera_matrix'][0][0] += 100
            path.write_text(json.dumps(changed), encoding='utf-8')
            return deepcopy(self.report)
        with patch('scanner_app.services.calibrate_intrinsics', side_effect=operation):
            self.w.calibrate_button.click(); self.wait()
        self.assertIs(self.w.last_calibration, self.report)
        self.assertIn('报告已写出但尚未核对', self.w.intrinsics_task_status.text())
        self.assertIn('写出后内容发生变化', self.w.saved_intrinsics.message.text())
        self.assertEqual(self.w.saved_intrinsics.pending['camera_matrix'], self.report['camera_matrix'])
        self.w.saved_intrinsics.retry_button.click(); self.wait()
        self.assertIs(self.w.last_calibration, self.report)
        self.assertIn('写出后内容发生变化', self.w.saved_intrinsics.message.text())


if __name__ == '__main__': unittest.main()
