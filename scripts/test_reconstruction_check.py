"""Readiness results must agree with reconstruction rules and preserve existing work."""
import json
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
import test_scanner_reconstruction as fixtures
from scanner_app.reconstruction import run_reconstruction
from scanner_app.reconstruction_check import check_reconstruction_inputs
from scanner_app.reconstruction_check_dialog import ReconstructionCheckDialog
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.stripe_setup import StripeSetupDialog
from scanner_app.task_control import TaskCancelled


class ReconstructionCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fixture = fixtures.ReconstructionTests()
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        f.geometry.write_text(json.dumps(f.parameters), encoding='utf-8')
        self.paths = dict(manifest_path=f.manifest, intrinsics_path=f.intrinsics, geometry_path=f.geometry)
        self.output = f.output.parent / 'checks'

    def check(self, **kwargs):
        return check_reconstruction_inputs(**self.paths, output_root=self.output, **kwargs)

    def test_pass_checks_all_frames_without_extracting_stripes_or_producing_cloud(self):
        originals = {path: path.read_bytes() for path in self.paths.values()}
        with patch('scanner_app.reconstruction_check.extract_stripe', side_effect=AssertionError('unexpected stripe check')):
            report = self.check()
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['checked_frames'], 2)
        self.assertEqual(json.loads(Path(report['result_path']).read_text(encoding='utf-8')), report)
        self.assertFalse(self.fixture.output.exists())
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)
        result = run_reconstruction(**self.paths, output_root=self.fixture.output)
        self.assertEqual(result['status'], 'completed')

    def test_collects_all_raw_errors_in_one_check_and_filters_details(self):
        Path(self.fixture.records[0]['image_path']).unlink()
        Path(self.fixture.records[1]['image_path']).write_bytes(b'wrong bytes')
        report = self.check()
        problems = [r for r in report['checks'] if r['status'] == 'failed']
        self.assertEqual(len(problems), 2)
        self.assertEqual(report['checked_frames'], 2)
        self.assertIn('缺失', problems[0]['detail'])
        self.assertIn('内容与记录不符', problems[1]['detail'])
        dialog = ReconstructionCheckDialog(report)
        try:
            self.assertEqual(dialog.filter.currentIndex(), 1)
            shown = [i for i in range(dialog.table.rowCount()) if not dialog.table.isRowHidden(i)]
            self.assertEqual(len(shown), 2)
            dialog.table.selectRow(shown[1])
            self.assertIn(self.fixture.records[1]['frame_id'], dialog.details.toPlainText())
            dialog.filter.setCurrentIndex(2)
            self.assertEqual(dialog.details.toPlainText(), '')
        finally:
            dialog.close()

    def test_invalid_geometry_uses_same_rejection_as_reconstruction_and_skips_images(self):
        self.fixture.parameters['poses'][0]['image_sha256'] = '0' * 64
        self.fixture.geometry.write_text(json.dumps(self.fixture.parameters), encoding='utf-8')
        with patch('scanner_app.reconstruction_check._read_frame', side_effect=AssertionError('no raw read')):
            report = self.check()
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['checked_frames'], 0)
        failed = next(r for r in report['checks'] if r['status'] == 'failed')
        with self.assertRaises(ValueError) as error:
            run_reconstruction(**self.paths, output_root=self.fixture.output)
        self.assertEqual(failed['diagnostic'], str(error.exception))

    def test_large_report_pages_searches_and_copies_all_filtered_rows(self):
        report = self.check()
        report['checks'] = [dict(category='原图', name=f'第 {i + 1} 帧', status='failed' if i % 3 == 0 else 'passed',
            detail='缺失' if i % 3 == 0 else '原图通过', path=f'C:/session/raw/{i:06d}.png',
            frame_id=f'frame_{i}', diagnostic='missing raw' if i % 3 == 0 else '') for i in range(100000)]
        dialog = ReconstructionCheckDialog(report, current=False)
        try:
            self.assertEqual(dialog.table.rowCount(), 200)
            self.assertEqual(len(dialog.filtered), 33334)
            dialog.next.click()
            self.assertEqual(dialog.visible[0], 600)
            self.assertIn('frame_600', dialog.details.toPlainText())
            self.assertEqual(dialog.table.verticalHeaderItem(0).text(), '601')
            dialog.copy.click()
            exported = json.loads(self.app.clipboard().text())
            self.assertEqual(len(exported['checks']), 33334)
            self.assertFalse(exported['input_selection_current'])
            self.assertEqual(exported['checks'][-1]['report_row'], 100000)
            self.assertEqual(exported['source_report'], report['result_path'])
            dialog.search.setText('099999.png')
            self.assertEqual(dialog.table.rowCount(), 1)
            self.assertIn('frame_99999', dialog.details.toPlainText())
            dialog.filter.setCurrentIndex(0)
            self.assertEqual(dialog.selected_index, 99999)
            dialog.search.clear()
            self.assertEqual(dialog.page.value(), 500)
            self.assertEqual(dialog.selected_index, 99999)
            report['checks'][99999]['detail'] = 'changed externally'
            self.assertNotIn('changed externally', dialog.details.toPlainText())
            dialog.search.setText('nothing matches this')
            self.assertEqual(dialog.table.rowCount(), 0)
            self.assertEqual(dialog.details.toPlainText(), '')
            self.assertFalse(dialog.copy.isEnabled())
            self.assertFalse(dialog.next.isEnabled())
            dialog.search.setText('MISSING RAW')
            self.assertEqual(len(dialog.filtered), 33334)
            self.assertEqual(dialog.page.value(), 1)
            self.assertEqual(dialog.table.rowCount(), 200)
        finally: dialog.close()

    def test_multiple_missing_inputs_are_reported_without_dependent_checks(self):
        self.fixture.geometry.unlink(); self.fixture.intrinsics.unlink()
        report = self.check()
        self.assertEqual(sum(r['status'] == 'failed' for r in report['checks']), 2)
        self.assertEqual(sum(r['status'] == 'skipped' for r in report['checks']), 2)

    def test_cancel_during_frame_check_publishes_no_incomplete_record(self):
        event = Event()
        def progress(done, total, message):
            if message == '逐帧核对原图' and done == 1:
                event.set()
        with self.assertRaises(TaskCancelled):
            self.check(cancel_event=event, on_progress=progress)
        self.assertFalse(self.output.exists())

    def test_input_change_during_check_cannot_report_passed(self):
        changed = False
        def progress(done, total, message):
            nonlocal changed
            if message == '逐帧核对原图' and not changed:
                with self.fixture.intrinsics.open('a', encoding='utf-8') as stream:
                    stream.write('\n')
                changed = True
        report = self.check(on_progress=progress)
        self.assertEqual(report['status'], 'failed')
        self.assertTrue(any(r['category'] == '一致性' and r['name'] == '相机内参' for r in report['checks']))

    def wait_finished(self, page):
        end = time.monotonic() + 3
        while page.is_running() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.01)
        self.assertFalse(page.is_running())

    def test_desktop_check_does_not_replace_cloud_and_input_change_invalidates_it(self):
        page = ReconstructionPage(); self.addCleanup(page.close)
        for key, path in self.paths.items():
            page.pickers[key].set_path(path)
        previous = dict(result_path='old_report.json')
        page.result = previous
        with patch('scanner_app.reconstruction_check.ROOT', self.output.parent):
            page.check_button.click()
            self.assertFalse(page.run_button.isEnabled())
            self.wait_finished(page)
        self.assertIs(page.result, previous)
        self.assertTrue(page.check_current)
        self.assertTrue(page.check_report_button.isEnabled())
        self.assertEqual(page.input_check['status'], 'passed')
        page.pickers['geometry_path'].set_path('different.json')
        self.assertFalse(page.check_current)
        self.assertIn('输入选择已改变', page.check_summary.text())

    def test_desktop_closing_cancels_check_and_preserves_previous_record(self):
        page = ReconstructionPage(); self.addCleanup(page.close)
        for key, path in self.paths.items():
            page.pickers[key].set_path(path)
        previous = self.check()
        page.show_input_check(previous)
        def checking(**kwargs):
            if not kwargs['cancel_event'].wait(2):
                raise AssertionError('cancel not delivered')
            raise TaskCancelled()
        with patch('scanner_app.reconstruction_check.check_reconstruction_inputs', side_effect=checking):
            page.check_button.click(); page.set_closing(); self.wait_finished(page)
        self.assertIs(page.input_check, previous)
        self.assertFalse(page.check_current)
        self.assertIn('已取消', page.check_summary.text())

    def test_desktop_batch_stripe_check_reports_blank_frame_and_preserves_cloud(self):
        self.fixture.replace_image(1, np.zeros((fixtures.SIZE[1], fixtures.SIZE[0]), dtype=np.uint8))
        self.fixture.geometry.write_text(json.dumps(self.fixture.parameters), encoding='utf-8')
        previous = run_reconstruction(**self.paths, output_root=self.fixture.output)
        cloud = Path(previous['ply_path']).read_bytes()
        page = ReconstructionPage(); self.addCleanup(page.close)
        for key, path in self.paths.items():
            page.pickers[key].set_path(path)
        page.result = previous
        with patch('scanner_app.reconstruction_check.ROOT', self.output.parent):
            page.check_stripes_button.click()
            self.assertFalse(page.check_stripes_button.isEnabled())
            self.wait_finished(page)
        report = page.input_check
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['stripe_summary'], dict(checked_frames=2, zero_stripe_frames=1))
        self.assertIn('1 帧未检出条纹', page.check_summary.text())
        self.assertIs(page.result, previous)
        self.assertEqual(Path(previous['ply_path']).read_bytes(), cloud)
        self.assertEqual(json.loads(Path(report['result_path']).read_text(encoding='utf-8')), report)
        stripe_rows = [r for r in report['checks'] if r['category'] == '条纹']
        self.assertEqual([r['status'] for r in stripe_rows], ['passed', 'failed'])
        for row, frame in zip(stripe_rows, previous['frames']):
            self.assertEqual(row['frame_id'], frame['frame_id'])
            self.assertEqual(row['stripe_counts'], {key: frame[key] for key in row['stripe_counts']})
        dialog = ReconstructionCheckDialog(report)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.table.rowCount(), 1)
        self.assertIn('未检出条纹 0/54', dialog.details.toPlainText())
        dialog.filter.setCurrentIndex(3)
        self.assertEqual(dialog.table.rowCount(), 2)
        self.assertIn('未检出条纹', dialog.table.item(0, 3).text())
        dialog.search.setText(self.fixture.records[0]['frame_id'])
        dialog.copy.click()
        exported = json.loads(self.app.clipboard().text())
        self.assertEqual(exported['checks'][0]['stripe_counts']['stripe_points'], 33)

    def test_check_list_opens_selected_frame_and_detects_replaced_inputs(self):
        self.fixture.replace_image(1, np.zeros((fixtures.SIZE[1], fixtures.SIZE[0]), dtype=np.uint8))
        self.fixture.geometry.write_text(json.dumps(self.fixture.parameters), encoding='utf-8')
        page = ReconstructionPage(); self.addCleanup(page.close)
        for key, path in self.paths.items():
            page.pickers[key].set_path(path)
        report = self.check(inspect_stripes=True)
        page.show_input_check(report)
        results = []

        def open_selected(dialog):
            self.assertTrue(dialog.preview.isEnabled())
            dialog.preview.click()

        def inspect_preview(dialog):
            end = time.monotonic() + 3
            while dialog.worker is not None and time.monotonic() < end:
                self.app.processEvents(); time.sleep(.01)
            self.assertIsNone(dialog.worker)
            results.append((dialog.frame.value(), dialog.preview, dialog.status.text(), dialog.save_button.isEnabled()))
            dialog.reject()
            return dialog.result()

        with patch.object(ReconstructionCheckDialog, 'exec_', open_selected), patch.object(StripeSetupDialog, 'exec_', inspect_preview):
            page.check_report_button.click()
            with self.fixture.geometry.open('a', encoding='utf-8') as stream:
                stream.write('\n')
            page.check_report_button.click()
        self.assertEqual(len(results), 2)
        index, preview, _, save_enabled = results[0]
        self.assertEqual(index, 2)
        self.assertEqual(preview['frame_id'], self.fixture.records[1]['frame_id'])
        self.assertEqual(preview['counts']['stripe_points'], 0)
        self.assertTrue(save_enabled)
        self.assertIsNone(results[1][1])
        self.assertIn('与检查记录不一致', results[1][2])
        self.assertFalse(results[1][3])
        dialog = ReconstructionCheckDialog(report, current=False)
        self.addCleanup(dialog.close)
        self.assertFalse(dialog.preview.isEnabled())

    def test_batch_stripe_check_skips_unreadable_frame_and_continues(self):
        Path(self.fixture.records[0]['image_path']).unlink()
        report = self.check(inspect_stripes=True)
        self.assertEqual(report['stripe_summary'], dict(checked_frames=1, zero_stripe_frames=0))
        stripe_rows = [r for r in report['checks'] if r['category'] == '条纹']
        self.assertEqual([r['status'] for r in stripe_rows], ['skipped', 'passed'])
        self.assertNotIn('stripe_counts', stripe_rows[0])


if __name__ == '__main__':
    unittest.main()
