"""Offline planning, task immutability and durable draft recovery."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.scan_draft import DEFAULT_DRAFT, validate_draft, draft_angles, save_draft, load_draft
from scanner_app.scan_page import ScanPage
from scanner_app.scan_plan_dialog import ScanPlanDialog
from scanner_app.work_document import load_document


class ScanDraftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_angles_reverse_repeat_precision_and_adjustable_drafts(self):
        draft = dict(DEFAULT_DRAFT, start_angle_deg=12.345, step_angle_deg=-.125, station_count=4)
        self.assertEqual(draft_angles(draft), (12.345, 12.22, 12.095, 11.97))
        self.assertEqual(draft_angles(dict(draft, step_angle_deg=0)), (12.345,) * 4)
        for values in (dict(start_angle_deg=1e6, step_angle_deg=1), dict(stability_deg=1)):
            invalid = dict(DEFAULT_DRAFT, **values)
            self.assertEqual(validate_draft(invalid), invalid)  # unfinished drafts survive recovery
            with self.assertRaises(ValueError): draft_angles(invalid)
        for values in (dict(station_count=True), dict(station_count=2.0), dict(step_angle_deg=float('nan')),
                       dict(settle_s=.1001), dict(station_count=10001), dict(motor_rpm=100)):
            with self.assertRaises(ValueError): validate_draft(dict(DEFAULT_DRAFT, **values))
        dialog = ScanPlanDialog(draft)
        self.assertEqual(dialog.table.item(3, 1).text(), '11.970')
        self.assertEqual(dialog.table.item(3, 2).text(), '-0.125')
        self.assertIn('当前位置', dialog.table.item(0, 2).text())
        dialog.close(); dialog.deleteLater()

    def test_atomic_save_failure_and_strict_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'draft.scanplan.json'
            save_draft(path, DEFAULT_DRAFT); before = path.read_bytes()
            with patch('scanner_app.scan_draft.os.replace', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError): save_draft(path, dict(DEFAULT_DRAFT, station_count=60))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            self.assertEqual(load_draft(path), DEFAULT_DRAFT)
            for payload in (b'bad', b' ' * 65537, json.dumps(dict(format='luma_scan_plan', version=True, draft=DEFAULT_DRAFT)).encode(),
                            json.dumps(dict(format='luma_scan_plan', version=1, draft=dict(DEFAULT_DRAFT, source='hardware'))).encode()):
                path.write_bytes(payload)
                with self.assertRaises(ValueError): load_draft(path)

    def test_offline_plan_roundtrip_invalid_load_preserves_input_and_never_creates_job(self):
        with tempfile.TemporaryDirectory() as folder:
            camera = Mock(); page = ScanPage(camera, root=folder)
            try:
                self.assertFalse(page.create_button.isEnabled())
                self.assertTrue(page.preview_plan_button.isEnabled())
                page.start_angle.setValue(-20); page.step_angle.setValue(2.5); page.count.setValue(17)
                original = page.draft(); path = Path(folder) / 'plan.scanplan.json'
                self.assertTrue(page.save_plan_to(path))
                page.reset_plan_button.click(); self.assertEqual(page.draft(), DEFAULT_DRAFT)
                self.assertTrue(page.load_plan_from(path)); self.assertEqual(page.draft(), original)
                path.write_text('{}')
                self.assertFalse(page.load_plan_from(path)); self.assertEqual(page.draft(), original)
                page.stability.setValue(2)
                self.assertIn('草稿已修改', page.draft_status.text())
                self.assertFalse(page.preview_plan_button.isEnabled())
                self.assertTrue(page.save_plan_to(path))
                self.assertIn('草稿待调整', page.draft_summary.text())
                self.assertIsNone(page.job); self.assertFalse(page.start_button.isEnabled())
                self.assertFalse(camera.mock_calls)
                self.assertEqual(list(Path(folder).iterdir()), [path])
            finally:
                page.close(); page.deleteLater()

    def test_creating_job_binds_camera_but_draft_edits_do_not_mutate_existing_job(self):
        with tempfile.TemporaryDirectory() as folder:
            camera = Mock(); page = ScanPage(camera, demo=True, root=folder)
            try:
                page.set_camera_state(dict(connected=True, frame_available=True, serial='DEMO', exposure_us=2000., gain_db=0.),
                                      dict(serial='DEMO', width=1280, height=960))
                page.apply_draft(dict(DEFAULT_DRAFT, start_angle_deg=10., step_angle_deg=-2.5, station_count=3))
                page.create_job(); job = page.job
                self.assertEqual(job.plan.angles_deg, (10., 7.5, 5.))
                saved = (job.directory / 'scan_job.json').read_bytes()
                page.reset_plan_button.click()
                self.assertIs(page.job, job); self.assertEqual((job.directory / 'scan_job.json').read_bytes(), saved)
                self.assertTrue(page.start_button.isEnabled())
                page.stability.setValue(1)
                self.assertFalse(page.create_button.isEnabled())
                self.assertTrue(page.start_button.isEnabled())  # existing valid task remains usable
                page.create_job(); self.assertIs(page.job, job)
                self.assertFalse(camera.mock_calls)
            finally:
                page.close(); page.deleteLater()

    def test_work_document_preserves_draft_and_migrates_old_work_without_device_commands(self):
        import test_work_document as fixtures
        fixture = fixtures.WorkDocumentTests(); fixture.setUpClass(); fixture.setUp()
        w = fixture.w
        try:
            for mock in fixture.mocks[:4]: mock.reset_mock()
            original = dict(DEFAULT_DRAFT, station_count=400, step_angle_deg=-.9, stability_deg=1.)
            w.scan_page.apply_draft(original)
            path = fixture.root / 'scan.luma.json'
            self.assertTrue(w.work_document.save_to(path))
            saved = load_document(path); self.assertEqual(saved['version'], 5)
            w.scan_page.reset_plan_button.click(); w.work_document.apply(saved)
            self.assertEqual(w.scan_page.draft(), original)
            self.assertFalse(w.scan_page.preview_plan_button.isEnabled())
            self.assertTrue(w.work_document.checkpoint())
            for version in (1, 2):
                legacy = deepcopy(saved); legacy['version'] = version; legacy.pop('scan_draft')
                legacy['reconstruction'].pop('laser_calibration_sha256')
                for section in ('laser', 'axis'): legacy[section].pop('intrinsics_sha256')
                if version == 1: legacy['intrinsics'].pop('target_type')
                w.work_document.apply(legacy)
                self.assertEqual(w.scan_page.draft(), DEFAULT_DRAFT)
            self.assertIsNone(w.scan_page.job)
            for mock in fixture.mocks[:4]: self.assertFalse(mock.called)
        finally:
            deadline = time.monotonic() + 5
            while w.session_catalog.worker is not None and time.monotonic() < deadline:
                fixture.app.processEvents(); time.sleep(.01)
            fixture.tearDown()


if __name__ == '__main__':
    unittest.main()
