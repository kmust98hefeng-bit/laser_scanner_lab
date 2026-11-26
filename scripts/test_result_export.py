"""Result handoff preserves originals, verified geometry and failed-export destinations."""
import hashlib
import json
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication, QFileDialog
from scanner_app.cloud_io import load_result, hash_file
from scanner_app.reconstruction import _write_cloud
from scanner_app.result_export import export_coordinates, export_result
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled
import test_scanner_reconstruction as fixtures
import numpy as np


class ResultExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fixture = fixtures.ReconstructionTests()
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        raw = self.fixture.reconstruct()
        self.report, self.preview = load_result(raw['result_path'])
        self.source = Path(self.report['result_path'])
        self.destination = self.source.parent.parent / 'delivery.zip'
        self.originals = {p: p.read_bytes() for p in self.source.parent.iterdir() if p.is_file()}
        self.measurement = dict(indices=self.preview['indices'][:2].tolist(),
            points_mm=self.preview['points'][:2].tolist(), distance_mm=99999,
            delta_mm=(self.preview['points'][1] - self.preview['points'][0]).tolist())

    def export(self, **options):
        return export_result(self.source, self.destination,
            expected_report_sha256=self.report['viewer_report_sha256'],
            expected_ply_sha256=self.report['viewer_ply_sha256'], **options)

    def unchanged(self):
        for path, data in self.originals.items():
            self.assertEqual(path.read_bytes(), data)
        self.assertEqual(list(self.destination.parent.glob('.luma_export_*')), [])

    def test_actual_reconstruction_exports_full_cloud_and_reopens_after_move(self):
        result = self.export(measurement=self.measurement)
        self.assertTrue(result['measurement_included'])
        relocated = self.destination.parent / 'relocated'
        with zipfile.ZipFile(self.destination) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read('manifest.json'))
            self.assertEqual(set(archive.namelist()), set(manifest['files']) | {'manifest.json'})
            for name, item in manifest['files'].items():
                data = archive.read(name)
                self.assertEqual(len(data), item['bytes'])
                self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])
            self.assertEqual(archive.read('source_report.json'), self.originals[self.source])
            measure = json.loads(archive.read('measurement.json'))
            self.assertLess(measure['distance_mm'], 100)
            self.assertEqual(measure['indices'], self.measurement['indices'])
            self.assertIn('不含原始采集图', archive.read('README.txt').decode())
            self.assertFalse(manifest['raw_inputs_included'])
            archive.extractall(relocated)  # Only the archive just produced by this test.
        loaded, preview = load_result(relocated / 'report.json')
        self.assertEqual(loaded['vertex_count'], self.report['vertex_count'])
        self.assertEqual(preview['sha256'], self.preview['sha256'])
        self.assertEqual(loaded['ply_path'], str(relocated / 'cloud.ply'))
        self.unchanged()

    def test_export_keeps_vertices_beyond_preview_sampling_limit(self):
        cloud = self.source.parent / 'large.ply'
        _write_cloud(cloud, np.arange(66003, dtype=float).reshape(-1, 3))
        report = json.loads(self.source.read_bytes())
        report.update(vertex_count=22001, ply_sha256=hash_file(cloud), ply_path=str(cloud), ply_relative_path=cloud.name)
        # This standalone point fixture has no mapping to the source reconstruction's frames.
        report.pop('vertex_order', None)
        self.source.write_text(json.dumps(report), encoding='utf-8')
        self.report, self.preview = load_result(self.source)
        self.assertLess(len(self.preview['points']), 22001)
        self.export()
        with zipfile.ZipFile(self.destination) as archive:
            self.assertEqual(archive.read('cloud.ply'), cloud.read_bytes())
            self.assertEqual(json.loads(archive.read('report.json'))['vertex_count'], 22001)
        for suffix, delimiter, skiprows in (('.xyz', None, 0), ('.csv', ',', 1)):
            destination = self.destination.with_suffix(suffix)
            result = export_coordinates(self.source, destination,
                expected_report_sha256=self.report['viewer_report_sha256'],
                expected_ply_sha256=self.report['viewer_ply_sha256'])
            self.assertEqual(result['sha256'], hash_file(destination))
            points = np.loadtxt(destination, delimiter=delimiter, skiprows=skiprows)
            np.testing.assert_array_equal(points, np.arange(66003, dtype=float).reshape(-1, 3))
            self.assertEqual(result['vertex_count'], 22001)

    def test_coordinate_export_validates_destination_and_source_before_publish(self):
        destination = self.destination.with_suffix('.csv')
        destination.write_bytes(b'previous')
        args = dict(expected_report_sha256=self.report['viewer_report_sha256'],
                    expected_ply_sha256=self.report['viewer_ply_sha256'], overwrite=True)
        event = Event()
        def cancel(done, total, message):
            if message == '回读核对坐标文件':
                event.set()
        with self.assertRaises(TaskCancelled):
            export_coordinates(self.source, destination, **args, cancel_event=event, on_progress=cancel)
        self.assertEqual(destination.read_bytes(), b'previous')
        cloud = Path(self.report['ply_path'])
        cloud.write_bytes(self.originals[cloud] + b'changed')
        with self.assertRaises(ValueError):
            export_coordinates(self.source, destination, **args)
        self.assertEqual(destination.read_bytes(), b'previous')
        cloud.write_bytes(self.originals[cloud])
        def replace(done, total, message):
            if message == '坐标文件校验完成，正在保存':
                destination.write_bytes(b'new owner')
        with self.assertRaises(FileExistsError):
            export_coordinates(self.source, destination, **args, on_progress=replace)
        self.assertEqual(destination.read_bytes(), b'new owner')
        self.unchanged()

    def test_coordinate_export_button_writes_csv_header_and_reports_millimetres(self):
        page = ReconstructionPage()
        self.addCleanup(page.close)
        page.show_result(self.report, self.preview)
        destination = self.destination.with_suffix('.csv')
        with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(destination.with_suffix('')), 'CSV 坐标表 (*.csv)')):
            page.export_coordinates_button.click()
        deadline = time.monotonic() + 5
        while page.worker is not None and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertIsNone(page.worker)
        self.assertIn('单位 mm', page.status.text())
        self.assertEqual(page.export_path.text(), str(destination))
        self.assertTrue(destination.read_bytes().startswith(b'x_mm,y_mm,z_mm\n'))
        np.testing.assert_array_equal(np.loadtxt(destination, delimiter=',', skiprows=1), self.preview['points'])
        self.assertIs(page.result, self.report)
        self.unchanged()

    def test_cancel_during_copy_and_at_commit_preserves_existing_destination(self):
        self.destination.write_bytes(b'previous delivery')
        for phase in ('打包完整点云', '结果包校验完成，正在保存'):
            event = Event()
            def progress(done, total, message):
                if message == phase: event.set()
            with self.subTest(phase=phase), self.assertRaises(TaskCancelled):
                self.export(overwrite=True, cancel_event=event, on_progress=progress)
            self.assertEqual(self.destination.read_bytes(), b'previous delivery')
            self.unchanged()

    def test_report_or_cloud_changed_since_view_refuses_export(self):
        self.source.write_bytes(self.originals[self.source] + b' ')
        with self.assertRaisesRegex(ValueError, '报告已改变'):
            self.export()
        self.source.write_bytes(self.originals[self.source])
        cloud = Path(self.report['ply_path'])
        cloud.write_bytes(self.originals[cloud] + b'changed')
        with self.assertRaises(ValueError): self.export()
        self.assertFalse(self.destination.exists())

    def test_cloud_changes_after_validation_cannot_be_published(self):
        cloud = Path(self.report['ply_path'])
        changed = False
        def progress(done, total, message):
            nonlocal changed
            if message == '打包完整点云' and not changed:
                changed = True
                cloud.write_bytes(self.originals[cloud] + b'changed')
        with self.assertRaisesRegex(ValueError, '导出期间改变'):
            self.export(on_progress=progress)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.glob('.luma_export_*')), [])

    def test_wrong_measurement_rejected_and_legacy_integrity_preserved(self):
        bad = dict(self.measurement, points_mm=[[0, 0, 0], [1, 2, 3]])
        with self.assertRaisesRegex(ValueError, '测量坐标'): self.export(measurement=bad)
        value = json.loads(self.source.read_bytes()); value.pop('ply_sha256')
        self.source.write_text(json.dumps(value), encoding='utf-8')
        self.report, self.preview = load_result(self.source)
        self.export()
        with zipfile.ZipFile(self.destination) as archive:
            portable = json.loads(archive.read('report.json'))
            self.assertEqual(portable['delivery']['source_integrity'], 'legacy_without_hash')
            self.assertIn('不能证明之前未被修改', archive.read('README.txt').decode())
            self.assertNotIn('measurement.json', archive.namelist())
            moved = self.destination.parent / 'legacy_delivery'
            archive.extractall(moved)
        reopened, _ = load_result(moved / 'report.json')
        self.assertEqual(reopened['viewer_source_integrity'], 'legacy_without_hash')
        self.assertIn('打包前', reopened['viewer_notice'])

    def test_destination_created_during_export_and_publication_failure_preserve_files(self):
        def progress(done, total, message):
            if message == '结果包校验完成，正在保存': self.destination.write_bytes(b'other export')
        with self.assertRaises(FileExistsError): self.export(on_progress=progress)
        self.assertEqual(self.destination.read_bytes(), b'other export')
        with patch('scanner_app.result_export.os.replace', side_effect=OSError('disk unavailable')):
            with self.assertRaises(OSError): self.export(overwrite=True)
        self.assertEqual(self.destination.read_bytes(), b'other export')
        self.unchanged()

    def test_ui_export_captures_measurement_and_retains_cloud_on_error_and_cancel(self):
        page = ReconstructionPage()
        page.show_result(self.report, self.preview)
        page.show_measurement(self.measurement)
        def wait():
            deadline = time.monotonic() + 5
            while page.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.01)
            self.assertIsNone(page.worker)
        try:
            self.assertTrue(page.export_to(self.destination))
            page.show_measurement(None)
            wait()
            self.assertIn('包含当前两点测量', page.status.text())
            self.assertEqual(page.export_path.text(), str(self.destination))
            with zipfile.ZipFile(self.destination) as archive:
                self.assertIn('measurement.json', archive.namelist())
            self.assertTrue(page.export_to(self.destination)); wait()
            self.assertIn('导出失败', page.status.text())
            self.assertIs(page.result, self.report)
            with patch('scanner_app.result_export.export_result', side_effect=TaskCancelled()):
                self.assertTrue(page.export_to(self.destination)); wait()
            self.assertIn('导出已取消', page.status.text())
            self.assertIs(page.result, self.report)
            self.assertEqual(len(page.preview.points), len(self.preview['points']))
            self.unchanged()
        finally:
            page.close()

    def test_closing_page_cancels_real_export_worker_and_preserves_existing_package(self):
        self.destination.write_bytes(b'previous delivery')
        page = ReconstructionPage(); page.show_result(self.report, self.preview)
        entered = Event()
        def held_export(*args, **kwargs):
            entered.set()
            self.assertTrue(kwargs['cancel_event'].wait(3))
            return export_result(*args, **kwargs)
        with patch('scanner_app.result_export.export_result', side_effect=held_export):
            try:
                page.export_to(self.destination, overwrite=True)
                self.assertTrue(entered.wait(2))
                page.set_closing()
                deadline = time.monotonic() + 4
                while page.worker is not None and time.monotonic() < deadline:
                    self.app.processEvents(); time.sleep(.01)
                self.assertIsNone(page.worker)
                self.assertFalse(page.export_result_button.isEnabled())
                self.assertEqual(self.destination.read_bytes(), b'previous delivery')
                self.unchanged()
            finally:
                page.close()


if __name__ == '__main__': unittest.main()
