"""Operator edits remain drafts until explicitly saved; original evidence stays intact."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication

from scanner_app.laser_calibration import _pairs
from scanner_app.laser_calibration_page import LaserCalibrationPage, PairingDialog
from scanner_app.laser_pairing import load_pairing_draft, save_pairing_revision, validate_pairing_draft
from scanner_app.task_control import TaskCancelled
import test_scanner_laser_calibration as laser_fixture


class PairingEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fixture = laser_fixture.LaserCalibrationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.records, self.payload = self.fixture.records, self.fixture.pairing
        self.source = self.fixture.pairing_path
        self.source.write_text(json.dumps(self.payload), encoding='utf-8')
        self.original_bytes = self.source.read_bytes()

    def dialog(self, payload=None):
        result = PairingDialog(self.fixture.manifest, self.records, None, payload or self.payload)
        def close():
            result.close(); self.wait_previews(result); result.deleteLater(); self.app.processEvents()
        self.addCleanup(close)
        return result

    def wait_previews(self, dialog):
        deadline = time.monotonic() + 5
        while any(view.worker is not None for view in dialog.previews) and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(all(view.worker is None for view in dialog.previews))

    def test_edit_cancel_and_commit_keep_unrelated_pairs_and_source(self):
        dialog = self.dialog()
        dialog.table.selectRow(0)
        dialog.edit_button.click()
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertFalse(dialog.add_button.isEnabled())
        self.assertEqual(dialog.frame_choices[0].count(), 2)
        dialog.role.setCurrentIndex(dialog.role.findData('holdout'))
        dialog.cancel_edit_button.click()
        self.assertEqual(dialog.pairs, self.payload['pairs'])
        dialog.table.selectRow(0)
        dialog.edit_button.click()
        dialog.role.setCurrentIndex(dialog.role.findData('holdout'))
        dialog.stationary.setChecked(True)
        dialog.add_button.click()
        self.assertEqual(dialog.pairs[0]['role'], 'holdout')
        self.assertEqual(dialog.pairs[1:], self.payload['pairs'][1:])
        self.assertIn('草稿', dialog.counts.text())
        dialog.save_button.click()
        self.assertEqual(dialog.payload['pairs'][0]['role'], 'holdout')
        with self.assertRaisesRegex(ValueError, 'at least three'):
            _pairs(dialog.payload, self.records)
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_no_edit_roundtrip_preserves_numeric_precision_and_custom_fields(self):
        payload = deepcopy(self.payload)
        payload['target']['square_mm'] = 10.123456789
        payload['stripe']['min_contrast'] = 25.123456789
        payload['annotation'] = 'original pairing'
        dialog = self.dialog(payload)
        dialog.save_button.click()
        self.assertEqual(dialog.payload, payload)

    def test_draft_roundtrip_and_failed_publish_do_not_overwrite_source(self):
        draft = deepcopy(self.payload)
        draft['pairs'] = draft['pairs'][:1]
        directory = self.source.parent / 'revisions'
        path = save_pairing_revision(directory, draft, self.records)
        self.assertEqual(load_pairing_draft(path, self.records), draft)
        with patch('scanner_app.laser_pairing.Path.rename', side_effect=OSError('disk unavailable')):
            with self.assertRaises(OSError):
                save_pairing_revision(directory, draft, self.records)
        self.assertEqual(list(directory.iterdir()), [path.parent])
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_mismatched_manifest_duplicate_frames_and_invalid_roi_are_rejected(self):
        for mutation in ('hash', 'duplicate', 'roi', 'schema'):
            payload = deepcopy(self.payload)
            if mutation == 'hash':
                payload['pairs'][0]['off_image_sha256'] = '0' * 64
            elif mutation == 'duplicate':
                payload['pairs'].append(deepcopy(payload['pairs'][0]))
            elif mutation == 'roi':
                payload['stripe']['roi'] = [0, 0, 10000, 10000]
            else:
                payload['schema_version'] = True
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_pairing_draft(payload, self.records)

    def test_preview_rejects_changed_image_and_clears_previous_pixmap(self):
        dialog = self.dialog()
        dialog.table.selectRow(0)
        dialog.edit_button.click()
        view = dialog.previews[0]
        choice = dialog.frame_choices[0]
        dialog.preview_frame(choice, view)
        self.wait_previews(dialog)
        self.assertIsNotNone(view.canvas.gray)
        Path(self.records[choice.currentData()]['image_path']).write_bytes(b'changed source')
        dialog.preview_frame(choice, view)
        self.wait_previews(dialog)
        self.assertIsNone(view.canvas.gray)
        self.assertIn('原图未载入', view.status.text())
        self.assertIn('SHA256', view.status.toolTip())

    def test_page_edit_saves_new_revision_without_replacing_original(self):
        page = LaserCalibrationPage()
        self.addCleanup(page.close)
        page.manifest_path.setText(str(self.fixture.manifest))
        page.pairing_path.setText(str(self.source))
        def edit(dialog):
            dialog.laser.setText('line_edited')
            dialog.confirm_save()
            return dialog.Accepted
        with patch.object(PairingDialog, 'exec_', edit), \
                patch('scanner_app.laser_calibration_page.ROOT', self.source.parent):
            page.edit_pairing_button.click()
        saved = Path(page.pairing_path.text())
        self.assertNotEqual(saved, self.source)
        self.assertEqual(load_pairing_draft(saved, self.records)['laser_id'], 'line_edited')
        self.assertEqual(self.source.read_bytes(), self.original_bytes)
        previous = page.pairing_path.text()
        with patch.object(PairingDialog, 'exec_', return_value=0):
            page.edit_pairing_button.click()
        self.assertEqual(page.pairing_path.text(), previous)

    def test_failed_and_cancelled_resolve_preserve_last_success(self):
        page = LaserCalibrationPage()
        self.addCleanup(page.close)
        for picker in page.pickers.values():
            picker.set_path(self.source)
        report = dict(result_path=str(self.source), laser_plane={'coefficients': [1, 0, 0, -1]},
                      train={'pair_count': 3, 'rms_mm': .1},
                      holdout={'pair_count': 1, 'rms_mm': .2, 'max_abs_mm': .3})
        page.show_result(report)
        summary = page.summary.text()
        for outcome in ('failure', 'cancel'):
            def processing(**kwargs):
                if outcome == 'failure':
                    raise ValueError('invalid new input')
                if not kwargs['cancel_event'].wait(2):
                    raise AssertionError('cancel was not delivered')
                raise TaskCancelled()
            with patch('scanner_app.laser_calibration.run_laser_calibration', side_effect=processing):
                page.run_button.click()
                if outcome == 'cancel':
                    page.progress.cancel_button.click()
                deadline = time.monotonic() + 3
                while page.is_running() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertFalse(page.is_running())
                self.assertIs(page.result, report)
                self.assertEqual(page.summary.text(), summary)
                self.assertTrue(page.use_button.isEnabled())
                self.assertIn('保留上一次', page.status.text())


if __name__ == '__main__':
    unittest.main()
