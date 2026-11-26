"""Reference relocation preserves evidence, unfinished work and dialog lifetime."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication, QDialog
from scanner_app.work_document import FORMAT
from scanner_app.work_references import folder_replacements, inspect_references, relocate_references
from scanner_app.work_references_dialog import WorkReferencesDialog
from scanner_app.task_control import TaskCancelled
import test_work_document as work_fixtures


def fixture_document(root):
    directory = root / 'old'; directory.mkdir()
    (directory / 'frame.png').write_bytes(b'raw reference fixture')
    (directory / 'frame.json').write_bytes(b'capture metadata fixture')
    (directory / 'report.json').write_bytes(b'{}')
    digest = lambda name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
    record = dict(frame_id='frame1', image_path=str(directory / 'frame.png'), image_sha256=digest('frame.png'),
                  source='hardware', serial='TEST', width=16, height=12,
                  capture_metadata=dict(path=str(directory / 'frame.json'), sha256=digest('frame.json')))
    board = dict(columns=9, rows=6, square_mm=12.5)
    return dict(format=FORMAT, version=2, mode='hardware', page=1, calibration_tab=2,
        reports=dict(intrinsics=str(directory / 'report.json'), laser='', axis='', reconstruction=''),
        intrinsics=dict(**board, target_type='checkerboard', records=[record], holdout_hashes=[record['image_sha256']]),
        laser=dict(manifest_path='', intrinsics_path='', pairing_path=''),
        reconstruction=dict(manifest_path='', intrinsics_path='', laser_calibration_path='', geometry_path=''),
        axis=dict(**board, manifest_path='', loaded_manifest_path='', intrinsics_path='', note='Measured angle draft',
                  records=[record], rows_data=[dict(angle_text='-0.', role='holdout')]))


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.document = fixture_document(self.root)
        shutil.copytree(self.root / 'old', self.root / 'new')
        self.original = deepcopy(self.document)

    def wait(self, dialog):
        deadline = time.monotonic() + 5
        while dialog.worker is not None and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertIsNone(dialog.worker)

    def test_directory_remap_preserves_shared_records_hashes_roles_and_original_files(self):
        contents = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        changes = folder_replacements(self.document, self.root / 'old', self.root / 'new')
        changed, rows = relocate_references(self.document, changes)
        self.assertEqual(len(rows), 3)
        self.assertEqual(sorted(item['status'] for item in rows), ['present', 'verified', 'verified'])
        self.assertEqual(changed['intrinsics']['records'][0]['image_path'], str(self.root / 'new/frame.png'))
        self.assertEqual(changed['axis']['records'][0]['capture_metadata']['path'], str(self.root / 'new/frame.json'))
        self.assertEqual(changed['axis']['rows_data'], self.document['axis']['rows_data'])
        self.assertEqual(changed['intrinsics']['holdout_hashes'], self.document['intrinsics']['holdout_hashes'])
        self.assertEqual(self.document, self.original)
        for path, data in contents.items(): self.assertEqual(path.read_bytes(), data)

    def test_wrong_same_name_and_post_review_modification_are_rejected(self):
        changes = folder_replacements(self.document, self.root / 'old', self.root / 'new')
        rows = inspect_references(self.document, changes)
        self.assertTrue(all(item['eligible'] for item in rows))
        (self.root / 'new/frame.png').write_bytes(b'different image')
        rows = inspect_references(self.document, changes)
        self.assertEqual(next(item for item in rows if item['path'].endswith('frame.png'))['status'], 'mismatch')
        with self.assertRaisesRegex(ValueError, '未应用任何'):
            relocate_references(self.document, changes)
        self.assertEqual(self.document, self.original)

    def test_missing_conflicting_hashes_and_cancel_are_explicit(self):
        value = deepcopy(self.document)
        value['axis']['records'][0] = deepcopy(value['axis']['records'][0])
        value['axis']['records'][0]['image_sha256'] = 'a' * 64
        value['reports']['axis'] = str(self.root / 'missing.json')
        rows = inspect_references(value)
        self.assertIn('conflict', [item['status'] for item in rows])
        self.assertIn('missing', [item['status'] for item in rows])
        event = Event()
        with self.assertRaises(TaskCancelled):
            inspect_references(self.document, cancel_event=event, on_progress=lambda *args: event.set())
        self.assertEqual(self.document, self.original)

    def test_dialog_applies_only_available_proposals_and_preserves_rejected_original_reference(self):
        (self.root / 'new/frame.png').write_bytes(b'wrong')
        dialog = WorkReferencesDialog(self.document)
        try:
            self.wait(dialog)
            dialog.propose(folder_replacements(self.document, self.root / 'old', self.root / 'new'))
            self.wait(dialog)
            self.assertIn('（2）', dialog.apply_button.text())
            dialog.search.setText('not-a-matching-path')
            self.assertFalse(dialog.locate_button.isEnabled())
            dialog.search.clear()
            dialog.apply_changes(); self.wait(dialog)
            self.assertEqual(dialog.result(), QDialog.Accepted)
            result = dialog.result_document
            self.assertEqual(result['intrinsics']['records'][0]['image_path'], str(self.root / 'old/frame.png'))
            self.assertEqual(result['intrinsics']['records'][0]['capture_metadata']['path'], str(self.root / 'new/frame.json'))
            self.assertEqual(self.document, self.original)
        finally: dialog.close()

    def test_close_cancels_background_read_before_dialog_finishes(self):
        entered, release = Event(), Event()
        from scanner_app.cloud_io import hash_file
        def held(path, cancel_event):
            entered.set()
            if not release.wait(3): raise RuntimeError('test timeout')
            return hash_file(path, cancel_event)
        with patch('scanner_app.work_references.hash_file', side_effect=held):
            dialog = WorkReferencesDialog(self.document)
            try:
                self.assertTrue(entered.wait(2))
                dialog.reject()
                self.assertIsNotNone(dialog.worker)
                release.set(); self.wait(dialog)
                self.assertEqual(dialog.result(), QDialog.Rejected)
                self.assertIsNone(dialog.result_document)
            finally:
                release.set()
                if dialog.worker: dialog.worker.wait(4000)
                dialog.close()


class ReferenceApplicationTests(unittest.TestCase):
    def test_reference_commit_is_dirty_preserves_disk_and_rejects_changed_work(self):
        fixture = work_fixtures.WorkDocumentTests(); fixture.setUpClass(); fixture.setUp()
        try:
            window = fixture.w; controller = window.work_document
            reference_root = fixture.root / 'references'; reference_root.mkdir()
            document = fixture_document(reference_root)
            controller.apply(document)
            path = fixture.root / 'saved.luma.json'
            self.assertTrue(controller.save_to(path)); saved = path.read_bytes()
            before = controller.snapshot()
            shutil.copytree(reference_root / 'old', reference_root / 'new')
            changed, _ = relocate_references(before, folder_replacements(before, reference_root / 'old', reference_root / 'new'))
            window.reconstruction_page.export_path.setText('previous_export.zip'); window.reconstruction_page.export_path.show()
            window.reconstruction_page.input_check = {'status': 'passed'}
            self.assertTrue(controller.apply_reference_changes(before, changed))
            self.assertIn('*', window.windowTitle())
            self.assertEqual(path.read_bytes(), saved)
            self.assertEqual(window.reconstruction_page.export_path.text(), '')
            self.assertIsNone(window.reconstruction_page.input_check)
            self.assertEqual(window.axis_calibration_page.table.item(0, 1).text(), '-0.')
            self.assertFalse(controller.apply_reference_changes(before, changed))
            self.assertTrue(controller.save_to(path))
            self.assertNotEqual(path.read_bytes(), saved)
        finally:
            import time
            deadline = time.monotonic() + 5
            while fixture.w.session_catalog.worker is not None and time.monotonic() < deadline:
                fixture.app.processEvents(); time.sleep(.01)
            fixture.tearDown()


if __name__ == '__main__': unittest.main()
