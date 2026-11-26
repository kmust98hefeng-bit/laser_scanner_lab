"""Work document recovery and UI isolation; no hardware access."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication, QMessageBox
from scanner_app.core import SessionStore
from scanner_app.work_document import load_document, save_document
from scanner_app.window import Workbench


class WorkDocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.windows = []
        self.patches = [
            patch('scanner_app.services.CameraWorker.start'),
            patch('scanner_app.services.StageWorker.start'),
            patch('scanner_app.services.CameraWorker.submit'),
            patch('scanner_app.services.StageWorker.submit'),
            patch('scanner_app.window.SessionStore', side_effect=lambda: SessionStore(self.root / 'captures')),
        ]
        self.mocks = [item.start() for item in self.patches]
        self.w = self.make_window()

    def make_window(self):
        window = Workbench(persist_work=True, recovery_root=self.root / 'recovery')
        window.work_document.timer.stop()
        window.clock_timer.stop()
        self.windows.append(window)
        return window

    def tearDown(self):
        for window in self.windows:
            window.close()
            window.deleteLater()
        self.app.processEvents()
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def fill(self):
        w = self.w
        image = self.root / 'input.png'
        image.write_bytes(b'raw reference only')
        record = dict(frame_id='frame1', image_path=str(image), image_sha256='a' * 64,
                      width=640, height=480, source='hardware', serial='camera1')
        w.board_columns.setValue(9)
        w.board_rows.setValue(6)
        w.board_square.setValue(12.345)
        w.calibration_records = [record]
        w.calibration_holdout = {'a' * 64}
        w.refresh_calibration_table()
        for page in (w.laser_calibration_page, w.reconstruction_page):
            for key, picker in page.pickers.items():
                target = self.root / (key + '.json')
                target.write_text('{}', encoding='utf-8')
                picker.set_path(target)
        axis = w.axis_calibration_page
        axis.records = {'frame1': record}
        axis.manifest.set_path(self.root / 'axis_manifest.jsonl')
        axis.loaded_manifest = axis.manifest.field.text()
        axis.intrinsics.set_path(self.root / 'axis_intrinsics.json')
        axis.note.setText('独立测量台面角度')
        axis.columns.setValue(9)
        axis.rows.setValue(6)
        axis.square.setValue(12.345)
        axis.populate_table([dict(angle_text='-0.', role='holdout')])
        w.calibration_tabs.setCurrentIndex(2)
        w.switch_page(1)
        w.last_calibration = {'result_path': str(self.root / 'intrinsics_result.json')}
        return w.work_document.snapshot()

    def test_empty_work_saves_and_page_change_can_be_recovered(self):
        self.assertTrue(self.w.work_document.save_to(self.root / 'empty.luma.json'))
        self.w.switch_page(5)
        self.assertTrue(self.w.work_document.checkpoint())
        recovered = load_document(self.w.work_document.recovery_path)
        self.assertEqual(recovered['axis']['loaded_manifest_path'], '')
        self.assertEqual(recovered['page'], 5)

    def test_full_ui_roundtrip_preserves_unfinished_angles_and_never_sends_device_commands(self):
        expected = self.fill()
        path = self.root / 'my_work.luma.json'
        self.assertTrue(self.w.work_document.save_to(path))
        w2 = self.make_window()
        for mock in self.mocks[:4]:
            mock.reset_mock()
        self.assertTrue(w2.work_document.load_from(path))
        self.assertEqual(w2.work_document.snapshot(), expected)
        self.assertEqual(w2.axis_calibration_page.table.item(0, 1).text(), '-0.')
        self.assertEqual(w2.calibration_holdout, {'a' * 64})
        self.assertEqual(w2.calibration_tabs.currentIndex(), 2)
        self.assertIsNone(w2.last_calibration)
        self.assertTrue(w2.work_document.report_actions['intrinsics'].isEnabled())
        for mock in self.mocks[:4]:
            mock.assert_not_called()
        self.assertTrue(any('缺失' in log['message'] for log in w2.logs))

    def test_crash_recovery_uses_separate_instance_file_and_preserves_dirty_state(self):
        expected = self.fill()
        self.assertTrue(self.w.work_document.checkpoint())
        w2 = self.make_window()
        controller = w2.work_document
        self.assertNotEqual(controller.recovery_path, self.w.work_document.recovery_path)
        self.assertEqual(controller.previous_recovery, self.w.work_document.recovery_path)
        self.assertTrue(controller.load_from(controller.previous_recovery, recovery=True))
        self.assertEqual(controller.snapshot(), expected)
        self.assertIsNone(controller.path)
        self.assertIn('*', w2.windowTitle())

    def test_bound_intrinsics_are_recovered_and_relocated_by_hash(self):
        from scanner_app.work_references import inspect_references, relocate_references
        original = self.root / 'intrinsics.json'
        original.write_bytes(b'{"fixture": true}')
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        review = dict(report_path=str(original), report_sha256=digest, report={})
        self.w.laser_calibration_page.set_intrinsics(review)
        self.w.axis_calibration_page.set_intrinsics(review)
        saved = self.root / 'jobs' / 'calibration.luma.json'
        self.assertTrue(self.w.work_document.save_to(saved))
        self.assertTrue(self.w.work_document.checkpoint())
        w2 = self.make_window()
        self.assertTrue(w2.work_document.load_from(saved))
        for page in (w2.laser_calibration_page, w2.axis_calibration_page):
            self.assertEqual(page.intrinsics_binding.expected_sha256, digest)
            self.assertIn('已恢复方案', page.intrinsics_binding.text())
        recovery = load_document(self.w.work_document.recovery_path)
        for section in ('laser', 'axis'):
            self.assertEqual(recovery[section]['intrinsics_sha256'], digest)
        original.write_bytes(b'{"fixture": false}')
        document = w2.work_document.snapshot()
        entry, = inspect_references(document)
        self.assertEqual(entry['status'], 'mismatch')
        self.assertEqual(entry['uses'], 2)
        replacement = self.root / 'copied.json'
        replacement.write_bytes(b'{"fixture": false}')
        changes = {str(original): str(replacement)}
        with self.assertRaises(ValueError): relocate_references(document, changes)
        replacement.write_bytes(b'{"fixture": true}')
        changed, _ = relocate_references(document, changes)
        w2.work_document.apply(changed)
        for section in ('laser', 'axis'):
            self.assertEqual(w2.work_document.snapshot()[section]['intrinsics_path'], str(replacement))
            self.assertEqual(w2.work_document.snapshot()[section]['intrinsics_sha256'], digest)
        old = load_document(saved)
        old['version'] = 4
        for section in ('laser', 'axis'): old[section].pop('intrinsics_sha256')
        w2.work_document.apply(old)
        self.assertIsNone(w2.axis_calibration_page.intrinsics_binding.expected_sha256)
        self.assertIsNone(w2.laser_calibration_page.intrinsics_binding.expected_sha256)

    def test_interrupted_replace_leaves_saved_document_intact(self):
        self.fill()
        path = self.root / 'work.luma.json'
        self.assertTrue(self.w.work_document.save_to(path))
        original = path.read_bytes()
        self.w.board_square.setValue(22)
        with patch('scanner_app.work_document.os.replace', side_effect=OSError('disk failure')):
            self.assertFalse(self.w.work_document.save_to(path))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.root.glob('*.tmp')), [])
        self.assertEqual(self.w.work_document.saved_snapshot['intrinsics']['square_mm'], 12.345)

    def test_invalid_document_and_cross_mode_load_are_atomic(self):
        before = self.fill()
        path = self.root / 'invalid.luma.json'
        variants = []
        invalid = deepcopy(before)
        invalid['axis']['rows_data'][0]['role'] = 'invalid'
        variants.append(invalid)
        invalid = deepcopy(before)
        invalid['intrinsics']['columns'] = float('nan')
        variants.append(invalid)
        invalid = deepcopy(before)
        invalid['mode'] = 'demo'
        variants.append(invalid)
        invalid = deepcopy(before)
        invalid['stage_command'] = 'enable'
        variants.append(invalid)
        for document in variants:
            path.write_text(json.dumps(document), encoding='utf-8')
            with patch('scanner_app.work_document_ui.QMessageBox.question') as question:
                self.assertFalse(self.w.work_document.load_from(path))
                question.assert_not_called()
            self.assertEqual(self.w.work_document.snapshot(), before)
        path.write_text('{"format":', encoding='utf-8')
        self.assertFalse(self.w.work_document.load_from(path))
        self.assertEqual(self.w.work_document.snapshot(), before)

    def test_busy_or_cancelled_replacement_keeps_current_work(self):
        before = self.fill()
        path = self.root / 'work.luma.json'
        replacement = deepcopy(before)
        replacement['intrinsics']['square_mm'] = 25
        save_document(path, replacement)
        self.w.stage_state['busy'] = True
        self.assertFalse(self.w.work_document.load_from(path))
        self.w.stage_state['busy'] = False
        with patch('scanner_app.work_document_ui.QMessageBox.question', return_value=QMessageBox.Cancel):
            self.assertFalse(self.w.work_document.load_from(path))
        self.assertEqual(self.w.work_document.snapshot(), before)

    def test_relative_references_follow_moved_work_directory(self):
        document = self.fill()
        directory = self.root / 'bundle'
        directory.mkdir()
        raw = directory / 'frame.png'
        raw.write_bytes(b'raw')
        document['intrinsics']['records'][0]['image_path'] = str(raw)
        path = directory / 'work.luma.json'
        save_document(path, document)
        self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['intrinsics']['records'][0]['image_path'], 'frame.png')
        moved = self.root / 'moved_bundle'
        directory.rename(moved)
        restored = load_document(moved / 'work.luma.json')
        self.assertEqual(Path(restored['intrinsics']['records'][0]['image_path']), moved / 'frame.png')


if __name__ == '__main__':
    unittest.main()
