"""Space exhaustion before motion and during saving, with offline recovery."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore
from scanner_app.scan_job import run_scan
from scanner_app.scan_page import ScanPage
from scanner_app.scan_history import read_scan_history
from scanner_app.storage_capacity import MIB, scan_budget, capacity_snapshot, require_capacity
import test_scan_job as fixture


class StorageCapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = fixture.ScanTests(); self.fx.setUp(); self.addCleanup(self.fx.tearDown)

    def disk(self, free):
        return patch('scanner_app.storage_capacity.shutil.disk_usage', return_value=SimpleNamespace(free=free))

    def test_budget_and_missing_directory_query_are_read_only(self):
        self.assertEqual(scan_budget((100, 100), 2), 2 * (11000 + 256 * 1024) + 16 * MIB)
        self.assertEqual(scan_budget((100, 100), 0), 0)
        target = self.fx.root / 'not_created' / 'raw'
        with self.disk(100):
            snapshot = capacity_snapshot(target, 101)
            self.assertFalse(snapshot['enough']); self.assertEqual(snapshot['checked_directory'], str(self.fx.root))
            with self.assertRaisesRegex(OSError, '释放空间'): require_capacity(target, 101)
        self.assertFalse(target.parent.exists())
        for size, count in (((0, 1), 1), ((5, 5), -1), ((True, 5), 1)):
            with self.assertRaises(ValueError): scan_budget(size, count)

    def test_insufficient_space_and_query_failure_prevent_all_device_preparation(self):
        for query in (self.disk(0), patch('scanner_app.storage_capacity.shutil.disk_usage', side_effect=OSError('offline disk'))):
            stage, camera = fixture.Stage(), fixture.Camera()
            with query:
                result = run_scan(self.fx.job, stage, camera, Event())
            self.assertEqual(result['status'], 'failed')
            self.assertFalse(camera.prepared); self.assertFalse(stage.moves); self.assertFalse(stage.stopped)
            self.assertEqual(self.fx.job.committed(), [])
            self.assertEqual(read_scan_history(self.fx.job)[0]['status'], 'failed')

    def test_space_loss_between_stations_stops_and_resume_keeps_original_frame(self):
        free = [100 * MIB]
        def progress(done, total, message):
            if done == 1: free[0] = 0
        with patch('scanner_app.storage_capacity.shutil.disk_usage', side_effect=lambda path: SimpleNamespace(free=free[0])):
            stage, camera = fixture.Stage(), fixture.Camera()
            result = run_scan(self.fx.job, stage, camera, Event(), progress)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(stage.moves, [0.]); self.assertTrue(stage.stopped and camera.released)
        self.assertEqual(camera.number, 1)
        first = self.fx.job.committed()[0]
        image = self.fx.job.directory / first['image_relative_path']; original = image.read_bytes()
        records = [json.loads(line) for line in Path(result['journal_path']).read_text(encoding='utf-8').splitlines()]
        self.assertTrue(any(row['phase'] == 'storage_checked' for row in records))
        self.assertEqual(read_scan_history(self.fx.job)[0]['status'], 'failed')
        resumed = fixture.Stage()
        with self.disk(100 * MIB): result = run_scan(self.fx.job, resumed, fixture.Camera(), Event())
        self.assertEqual(result['status'], 'completed'); self.assertEqual(resumed.moves, [15., -10.])
        self.assertEqual(image.read_bytes(), original)
        self.assertEqual(self.fx.job.committed()[0]['frame_id'], first['frame_id'])

    def test_unwritable_raw_directory_blocks_resume_before_devices(self):
        stop = Event()
        run_scan(self.fx.job, fixture.Stage(), fixture.Camera(), stop,
                 lambda done, total, message: stop.set() if done == 1 else None)
        directory = self.fx.job.directory
        originals = {path: path.read_bytes() for path in [directory / 'manifest.jsonl', *(directory / 'raw').iterdir()]}
        stage, camera = fixture.Stage(), fixture.Camera()
        with self.disk(100 * MIB), patch('scanner_app.scan_job.TemporaryFile', side_effect=PermissionError('denied')):
            result = run_scan(self.fx.job, stage, camera, Event())
        self.assertEqual(result['status'], 'failed')
        self.assertIn('原图目录写入检查失败', result['error'])
        self.assertFalse(camera.prepared or stage.moves or stage.stopped)
        self.assertEqual({path: path.read_bytes() for path in originals}, originals)
        self.assertEqual(len(self.fx.job.committed()), 1)

    def test_manual_save_checks_encoded_bytes_before_creating_frame_files(self):
        store = SessionStore(self.fx.root / 'manual'); store.new('demo')
        gray = np.zeros((12, 16), np.uint8); meta = dict(source='demo', serial='TEST', width=16, height=12)
        with self.disk(100 * MIB): store.save(gray, meta, {})
        originals = {p: p.read_bytes() for p in store.directory.rglob('*') if p.is_file()}
        with self.disk(0), self.assertRaisesRegex(OSError, '空间不足'):
            store.save(gray, meta, {})
        self.assertEqual(store.count, 1)
        self.assertEqual({p: p.read_bytes() for p in store.directory.rglob('*') if p.is_file()}, originals)
        with self.disk(100 * MIB): store.save(gray, meta, {})
        self.assertEqual(store.count, 2)

    def test_space_loss_after_trigger_never_commits_station_and_stops(self):
        free = [100 * MIB]
        def captured(metadata):
            free[0] = 0
            return metadata
        stage, camera = fixture.Stage(), fixture.Camera(captured)
        with patch('scanner_app.storage_capacity.shutil.disk_usage', side_effect=lambda path: SimpleNamespace(free=free[0])):
            result = run_scan(self.fx.job, stage, camera, Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(camera.number, 1); self.assertEqual(stage.moves, [0.])
        self.assertTrue(stage.stopped and camera.released)
        self.assertEqual(self.fx.job.committed(), [])
        self.assertIn('空间不足', result['error'])

    def test_ui_can_query_without_camera_and_recover_after_query_failure(self):
        camera = Mock(); page = ScanPage(camera, demo=True, root=self.fx.root)
        try:
            page.loaded(self.fx.job, [])
            def wait():
                end = time.monotonic() + 5
                while page.worker is not None and time.monotonic() < end:
                    self.app.processEvents(); time.sleep(.01)
                self.assertIsNone(page.worker)
            with self.disk(0): page.storage_button.click(); wait()
            self.assertIn('空间不足', page.storage_label.text())
            self.assertIn('未启动', page.status.text())
            with patch('scanner_app.storage_capacity.shutil.disk_usage', side_effect=OSError('unavailable')):
                page.storage_button.click(); wait()
            self.assertIn('查询失败', page.storage_label.text())
            with self.disk(100 * MIB), patch('scanner_app.scan_job.TemporaryFile', side_effect=PermissionError('denied')):
                page.storage_button.click(); wait()
            self.assertIn('空间满足预算，但写入检查失败', page.storage_label.text())
            with self.disk(100 * MIB): page.storage_button.click(); wait()
            self.assertIn('满足预算', page.storage_label.text())
            self.assertIn('写入检查通过', page.storage_label.text())
            self.assertEqual(list((self.fx.job.directory / 'raw').iterdir()), [])
            self.assertFalse((self.fx.job.directory / 'manifest.jsonl').exists())
            self.assertFalse(page.start_button.isEnabled()); camera.submit.assert_not_called()
            self.assertEqual(page.records, [])
        finally:
            page.close(); page.deleteLater()


if __name__ == '__main__':
    unittest.main()
