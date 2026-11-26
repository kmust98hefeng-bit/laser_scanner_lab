"""Acquisition workflow failures and UI integration, never serial or physical camera I/O."""
from concurrent.futures import Future
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event, Timer
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from scanner_app.core import SessionStore
from scanner_app.scan_job import DemoScanStage, ScanJob, ScanPlan, job_lease, run_scan


class Stage(DemoScanStage):
    def __init__(self):
        super().__init__()
        self.moves, self.stopped = [], False

    def move_to(self, target, deadline, cancel_event):
        super().move_to(target, deadline, cancel_event)
        self.moves.append(target)

    def stop_and_verify(self):
        self.stopped = True
        return super().stop_and_verify()


class Camera:
    def __init__(self, transform=None):
        self.number, self.prepared, self.released = 0, False, False
        self.transform = transform or (lambda value: value)

    def prepare(self, plan, job_id):
        self.plan, self.prepared = plan, True

    def request_capture(self, request_id):
        self.number += 1
        metadata = dict(source=self.plan.source, serial=self.plan.camera_serial, width=16, height=12,
                        frame_number=self.number, pixel_format='Mono8', scan_request_id=request_id,
                        trigger_perf_counter_ns=time.perf_counter_ns(), received_perf_counter_ns=time.perf_counter_ns(),
                        settings_readback=dict(ExposureTime=self.plan.exposure_us, Gain=self.plan.gain_db))
        reply = Future()
        reply.set_result((np.full((12, 16), self.number, np.uint8), self.transform(metadata)))
        return reply

    def release(self):
        self.released = True


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.plan = ScanPlan('demo', 'TEST', (16, 12), (0., 15., -10.), 2000., 0., settle_s=.1)
        self.job = ScanJob.create(self.plan, self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_hash_bound_raw_and_no_motion_when_already_complete(self):
        stage, camera = Stage(), Camera()
        result = run_scan(self.job, stage, camera, Event())
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(stage.moves, [0., 15., -10.])
        self.assertTrue(stage.stopped and camera.released)
        records = ScanJob.load(self.job.directory / 'scan_job.json').committed()
        self.assertEqual([r['stage_measured_output_deg'] for r in records], list(self.plan.angles_deg))
        self.assertTrue(all(r['association'] == 'verified_station_capture' for r in records))
        second_stage, second_camera = Stage(), Camera()
        again = run_scan(self.job, second_stage, second_camera, Event())
        self.assertEqual(again['status'], 'data_complete')
        self.assertFalse(second_camera.prepared)
        self.assertFalse(second_stage.moves)

    def test_legacy_plan_hash_and_unlabelled_frames_are_preserved(self):
        old_plan = asdict(self.plan)
        del old_plan['laser_id']
        expected = hashlib.sha256(json.dumps(old_plan, ensure_ascii=False, allow_nan=False,
                                            sort_keys=True).encode('utf-8')).hexdigest()
        job_path = self.job.directory / 'scan_job.json'
        original = json.loads(job_path.read_text(encoding='utf-8'))
        self.assertNotIn('laser_id', original['plan'])
        self.assertEqual(original['plan_sha256'], expected)
        self.assertEqual(ScanJob.load(job_path).plan.digest, expected)
        self.assertEqual(run_scan(self.job, Stage(), Camera(), Event())['status'], 'completed')
        self.assertTrue(all('laser_capture' not in row for row in self.job.committed()))

    def test_conflicting_camera_annotation_does_not_commit_station(self):
        from scanner_app.laser_capture import declared_laser
        job = ScanJob.create(replace(self.plan, laser_id='line_1'), self.root)
        camera = Camera(lambda metadata: {**metadata, 'laser_capture': declared_laser('on', 'line_2')})
        stage = Stage()
        outcome = run_scan(job, stage, camera, Event())
        self.assertIn('激光标注与扫描计划不一致', outcome['error'])
        self.assertEqual(stage.moves, [0.])
        self.assertTrue(stage.stopped and camera.released)
        self.assertEqual(job.committed(), [])

    def test_changed_laser_annotation_blocks_resume_before_preparing_devices(self):
        job = ScanJob.create(replace(self.plan, laser_id='line_1'), self.root)
        cancel = Event()
        outcome = run_scan(job, Stage(), Camera(), cancel,
                           lambda done, total, message: cancel.set() if done == 1 else None)
        self.assertEqual(outcome['status'], 'cancelled')
        record = job.committed()[0]
        record['laser_capture']['laser_id'] = 'line_2'
        payload = json.dumps(record, ensure_ascii=False) + '\n'
        Path(record['image_path']).with_suffix('.json').write_text(payload, encoding='utf-8')
        (job.directory / 'manifest.jsonl').write_text(payload, encoding='utf-8')
        stage, camera = Stage(), Camera()
        with self.assertRaisesRegex(ValueError, '第 1 站激光标注与扫描计划不一致'):
            run_scan(job, stage, camera, Event())
        self.assertFalse(stage.moves or camera.prepared)

    def test_cancel_after_commit_resume_only_remaining_absolute_targets(self):
        cancel, stage = Event(), Stage()

        def progress(done, total, message):
            if done == 1:
                cancel.set()

        result = run_scan(self.job, stage, Camera(), cancel, progress)
        self.assertEqual(result['status'], 'cancelled')
        first_id = self.job.committed()[0]['frame_id']
        resumed = Stage()
        self.assertEqual(run_scan(self.job, resumed, Camera(), Event())['status'], 'completed')
        self.assertEqual(resumed.moves, [15., -10.])
        records = self.job.committed()
        self.assertEqual(records[0]['frame_id'], first_id)
        self.assertEqual([row['frame_number'] for row in records], [1, 1, 2])

    def test_sidecar_mismatch_blocks_resume_before_devices(self):
        cancel = Event()
        run_scan(self.job, Stage(), Camera(), cancel,
                 lambda done, total, message: cancel.set() if done == 1 else None)
        record = self.job.committed()[0]
        path = Path(record['image_path']).with_suffix('.json')
        before = path.read_bytes()
        metadata = json.loads(before)
        metadata['settings_readback']['ExposureTime'] = 12000
        path.write_text(json.dumps(metadata), encoding='utf-8')
        stage, camera = Stage(), Camera()
        with self.assertRaisesRegex(ValueError, '第 1 站元数据.*清单不一致'):
            run_scan(self.job, stage, camera, Event())
        self.assertFalse(stage.moves or camera.prepared)
        path.write_bytes(before)
        self.assertEqual(run_scan(self.job, stage, camera, Event())['status'], 'completed')
        self.assertEqual(stage.moves, [15., -10.])

    def test_partial_scan_coverage_survives_reconstruction_and_reopening(self):
        from scanner_app.cloud_io import load_result
        from scanner_app.reconstruction import run_reconstruction
        from scanner_app.reconstruction_check import check_reconstruction_inputs
        from scanner_app.reconstruction_page import ReconstructionPage
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        from test_scanner_reconstruction import DISTORTION, MATRIX, SIZE, projected_stripe

        class StripeCamera(Camera):
            def request_capture(self, request_id):
                reply = super().request_capture(request_id)
                _, metadata = reply.result()
                metadata.update(width=SIZE[0], height=SIZE[1])
                gray = projected_stripe(0)[0] if self.number == 1 else np.full(SIZE[::-1], 17, np.uint8)
                result = Future()
                result.set_result((gray, metadata))
                return result

        job = ScanJob.create(replace(self.plan, image_size=tuple(SIZE), laser_id='line_1'), self.root)
        cancel = Event()
        def after_second_station(done, total, message):
            if done == 2:
                cancel.set()
        self.assertEqual(run_scan(job, Stage(), StripeCamera(), cancel, after_second_station)['status'], 'cancelled')
        manifest = job.directory / 'manifest.jsonl'
        records = job.committed()
        self.assertEqual(len(records), 2)
        expected_laser = dict(state='on', source='operator', laser_id='line_1')
        for record in records:
            self.assertEqual(record['laser_capture'], expected_laser)
            sidecar = Path(record['image_path']).with_suffix('.json')
            self.assertEqual(json.loads(sidecar.read_text(encoding='utf-8'))['laser_capture'], expected_laser)
        intrinsics, geometry = self.root / 'intrinsics.json', self.root / 'geometry.json'
        intrinsics.write_text(json.dumps(dict(source='demo', serial='TEST', image_size=SIZE,
            model='OpenCV pinhole + Brown distortion', camera_matrix=MATRIX.tolist(), distortion=DISTORTION.tolist())), encoding='utf-8')
        app = QApplication.instance() or QApplication([])
        dialog = RotaryGeometryDialog(manifest)
        try:
            dialog.scan_angles_button.click()
            self.assertIn('扫描任务', dialog.measurement.text())
            dialog.table.item(1, 2).setText('17.5')
            self.assertEqual(dialog.measurement.text(), '')
            dialog.measurement.setText('第二站角度由独立记录修正')
            dialog.point.setText('0, 0, 0'); dialog.direction.setText('0, 0, 1'); dialog.reference.setText('0')
            with patch('scanner_app.rotary_geometry.ROOT', self.root):
                dialog.save_button.click()
            self.assertEqual(dialog.result(), dialog.Accepted)
            payload = json.loads(Path(dialog.result_path).read_bytes())
        finally:
            dialog.close()
        self.assertEqual([item['angle_input'] for item in payload['poses']], ['scan_record', 'manual'])
        payload.update(laser_plane=dict(laser_id='line_1', coefficients=[0, 0, 1, -210]),
                       stripe=dict(scan_axis='rows', min_contrast=25))
        geometry.write_text(json.dumps(payload), encoding='utf-8')
        check = check_reconstruction_inputs(manifest, intrinsics, geometry, output_root=self.root / 'checks')
        self.assertEqual(check['status'], 'passed')
        self.assertEqual(check['scan_coverage']['pending_targets_deg'], [-10.])
        wrong_geometry = self.root / 'wrong_laser.json'
        wrong = json.loads(geometry.read_text(encoding='utf-8'))
        wrong['laser_plane']['laser_id'] = 'line_2'
        wrong_geometry.write_text(json.dumps(wrong), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '标注为 line_1，所选输入要求 line_2'):
            run_reconstruction(manifest, intrinsics, wrong_geometry, self.root / 'results')
        result = run_reconstruction(manifest, intrinsics, geometry, self.root / 'results')
        reopened, cloud = load_result(result['result_path'])
        coverage = reopened['scan_coverage']
        self.assertEqual(coverage['planned_stations'], 3)
        self.assertEqual([row['measured_deg'] for row in coverage['stations']], [0., 15.])
        self.assertEqual([row['reconstruction_angle_deg'] for row in reopened['frames']], [0., 17.5])
        self.assertEqual([row['reconstruction_angle_input'] for row in reopened['frames']], ['scan_record', 'manual'])
        self.assertGreater(coverage['stations'][0]['vertex_count'], 0)
        self.assertEqual(coverage['stations'][1]['vertex_count'], 0)
        page = ReconstructionPage()
        try:
            page.show_result(reopened, cloud)
            self.assertIn('部分扫描', page.status.text())
            self.assertIn('已采站点 2/3', page.output_summary.text())
            self.assertIn('出点站点 1/2', page.output_summary.text())
        finally:
            page.close()
            app.processEvents()

        payload['poses'][1]['measured_output_deg'] = 18.
        geometry.write_text(json.dumps(payload), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '重建角度与位姿变换不一致'):
            run_reconstruction(manifest, intrinsics, geometry, self.root / 'results')
        records[1]['scan_context']['plan_sha256'] = '0' * 64
        manifest.write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')
        payload['rotary_measurement']['manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        geometry.write_text(json.dumps(payload), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '站点记录与计划不一致'):
            run_reconstruction(manifest, intrinsics, geometry, self.root / 'results')
        self.assertEqual(list((self.root / 'results').glob('*/report.json')), [Path(result['result_path'])])

    def test_stale_capture_or_wrong_identity_never_commits_but_retains_raw(self):
        for field, value in (('trigger_perf_counter_ns', 1), ('serial', 'OTHER'), ('scan_request_id', '0' * 32)):
            with self.subTest(field=field):
                job = ScanJob.create(replace(self.plan, angles_deg=(0.,)), self.root)
                stage = Stage()
                result = run_scan(job, stage, Camera(lambda m: {**m, field: value}), Event())
                self.assertEqual(result['status'], 'failed')
                self.assertEqual(job.committed(), [])
                self.assertTrue(stage.stopped)
                self.assertEqual(len(list((job.directory / 'rejected').glob('*.png'))), 1)

    def test_cropped_capture_is_preserved_but_not_committed(self):
        stage = Stage()
        camera = Camera(lambda meta: {**meta, 'acquisition_window': {
            'offset_px': [3, 0], 'size_px': [16, 12]}})
        result = run_scan(self.job, stage, camera, Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(self.job.committed(), [])
        self.assertTrue(stage.stopped and camera.released)
        self.assertEqual(len(list((self.job.directory / 'rejected').glob('*.png'))), 1)

    def test_wrong_angle_or_stale_stage_prevents_trigger(self):
        for override in ({'output_deg': 2.}, {'perf_counter_ns': 1}, {'angle_source': 'motor_encoder'}):
            stage, camera = Stage(), Camera()
            observe = stage.observe
            stage.observe = lambda: {**observe(), **override}
            result = run_scan(self.job, stage, camera, Event())
            self.assertNotEqual(result['status'], 'completed')
            self.assertEqual(camera.number, 0)
            self.assertEqual(self.job.committed(), [])

    def test_exposure_movement_rejected(self):
        stage = Stage()
        camera = Camera()
        capture = camera.request_capture

        def moved(request):
            frame = capture(request)
            stage.angle += .02  # Within target tolerance, outside stationary window.
            return frame

        camera.request_capture = moved
        result = run_scan(self.job, stage, camera, Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(self.job.committed(), [])
        self.assertEqual(len(list((self.job.directory / 'rejected').glob('*.png'))), 1)

    def test_cancel_during_inflight_exposure_stops_first_and_preserves_late_frame(self):
        stage, camera, cancel = Stage(), Camera(), Event()
        capture = camera.request_capture
        timers = []

        def deferred(request):
            result = capture(request).result()
            future = Future()
            future.set_running_or_notify_cancel()
            timers.extend([Timer(.02, cancel.set), Timer(.12, lambda: future.set_result(result))])
            for timer in timers:
                timer.start()
            return future

        def release():
            self.assertTrue(stage.stopped)
            for timer in timers:
                timer.join()

        camera.request_capture, camera.release = deferred, release
        result = run_scan(self.job, stage, camera, cancel)
        self.assertEqual(result['status'], 'cancelled')
        self.assertEqual(self.job.committed(), [])
        self.assertEqual(len(list((self.job.directory / 'rejected').glob('*.png'))), 1)

    def test_repeated_frame_number_keeps_first_commit_and_rejects_second(self):
        result = run_scan(self.job, Stage(), Camera(lambda m: {**m, 'frame_number': 1}), Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(self.job.committed()), 1)
        self.assertIn('重复', result['error'])

    def test_image_corruption_blocks_resume_before_devices(self):
        cancel = Event()
        run_scan(self.job, Stage(), Camera(), cancel,
                 lambda done, total, message: cancel.set() if done == 1 else None)
        record = self.job.committed()[0]
        Path(record['image_path']).write_bytes(b'corrupt')
        stage, camera = Stage(), Camera()
        with self.assertRaisesRegex(ValueError, '哈希'):
            run_scan(self.job, stage, camera, Event())
        self.assertFalse(stage.moves or camera.prepared)

    def test_journal_failure_after_commit_does_not_duplicate_station(self):
        original = SessionStore._write_synced
        broken = False

        def failing(stream, contents):
            nonlocal broken
            if not broken and b'"phase": "committed"' in contents:
                broken = True
                raise OSError('journal full')
            original(stream, contents)

        with patch.object(SessionStore, '_write_synced', staticmethod(failing)):
            result = run_scan(self.job, Stage(), Camera(), Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(self.job.committed()), 1)
        stage = Stage()
        self.assertEqual(run_scan(self.job, stage, Camera(), Event())['status'], 'completed')
        self.assertEqual(stage.moves, [15., -10.])

    def test_manifest_write_failure_stops_and_keeps_rejected_image(self):
        stage = Stage()
        with patch.object(SessionStore, '_append_manifest', side_effect=OSError('disk full')):
            result = run_scan(self.job, stage, Camera(), Event())
        self.assertEqual(result['status'], 'failed')
        self.assertTrue(stage.stopped)
        self.assertEqual(self.job.committed(), [])
        self.assertEqual(len(list((self.job.directory / 'rejected').glob('*.png'))), 1)

    def test_double_owner_and_modified_plan_rejected(self):
        with job_lease(self.job.directory):
            with self.assertRaisesRegex(RuntimeError, '另一个窗口'):
                run_scan(self.job, Stage(), Camera(), Event())
        path = self.job.directory / 'scan_job.json'
        value = json.loads(path.read_text(encoding='utf-8'))
        value['plan']['angles_deg'][0] = 90
        path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '校验'):
            run_scan(self.job, Stage(), Camera(), Event())

    def test_stop_unknown_is_not_success_even_when_frames_committed(self):
        stage = Stage()
        stage.stop_and_verify = lambda: dict(disabled=False, stationary=False)
        result = run_scan(self.job, stage, Camera(), Event())
        self.assertEqual(result['status'], 'stop_unverified')
        self.assertEqual(len(self.job.committed()), 3)

    def test_demo_adapter_refuses_hardware(self):
        job = ScanJob.create(replace(self.plan, source='hardware'), self.root)
        result = run_scan(job, Stage(), Camera(), Event())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(job.committed(), [])


class ScanUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate, timeout=5):
        end = time.monotonic() + timeout
        while not predicate() and time.monotonic() < end:
            self.app.processEvents()
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_hardware_readiness_keeps_feedback_and_automatic_scan_separate(self):
        from scanner_app.window import Workbench
        with patch('scanner_app.window.CameraWorker.start'), patch('scanner_app.window.StageWorker.start'), patch(
                'scanner_app.window.StageWorker.submit') as submit:
            window = Workbench(False, persist_work=False)
        try:
            scan = window.scan_page
            self.assertEqual(scan.hardware_readiness['stage']['code'], 'disconnected')
            window.on_stage_state(dict(connected=True, feedback_valid=False, error='No complete CRC-valid reply'))
            self.assertEqual(scan.hardware_readiness['stage']['code'], 'reply_missing')
            self.assertIn('未收到有效设备回复', scan.readiness.text())
            window.on_stage_state(dict(connected=True, feedback_valid=True, error=None, alarm=0, angle_deg=None))
            self.assertEqual(scan.hardware_readiness['stage']['code'], 'feedback_available')
            window.on_stage_state(dict(alarm=1))
            self.assertEqual(scan.hardware_readiness['stage']['code'], 'alarm')
            window.on_stage_state(dict(alarm=0, control_recovery_required='stop_unverified_use_physical_emergency_stop'))
            self.assertEqual(scan.hardware_readiness['stage']['code'], 'stop_unverified')
            self.assertIn('物理急停', scan.readiness.text())
            self.assertIn('自动扫描待验收', scan.readiness.text())
            self.assertEqual(window.diagnostics()['hardware_scan_readiness'], scan.hardware_readiness)
            self.assertFalse(scan.start_button.isEnabled())
            submit.assert_called_once_with('enumerate')
        finally:
            self.wait_for(lambda: window.session_catalog.worker is None)
            window.close()
            self.app.processEvents()

    def test_page_runs_on_camera_owner_then_reopens_and_supplies_reconstruction(self):
        from scanner_app.services import CameraWorker
        from scanner_app.scan_page import ScanPage
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        with tempfile.TemporaryDirectory() as directory:
            camera = CameraWorker(SessionStore(directory), lambda: {}, demo=True)
            camera.start()
            page = ScanPage(camera, demo=True, root=directory)
            camera.state.connect(lambda state: page.set_camera_state(state, page.frame_metadata))
            camera.frame.connect(lambda gray, meta: page.set_camera_state(page.camera_state, meta))
            try:
                camera.submit('connect', serial='DEMO-MONO-001', exposure=2000, gain=0)
                self.wait_for(lambda: page.create_button.isEnabled())
                page.count.setValue(2)
                page.settle.setValue(.1)
                page.laser_id.setText('line_1')
                page.create_job()
                page.laser_id.setText('line_2')
                page.start()
                self.wait_for(lambda: page.worker is None)
                self.assertIn('扫描完成', page.status.text())
                self.assertEqual(len(page.records), 2)
                self.assertEqual([record['laser_capture']['laser_id'] for record in page.records], ['line_1', 'line_1'])
                self.assertIn('开光 line_1', page.plan_summary.text())
                self.assertIsNone(camera.scan_owner)
                self.assertTrue(camera.live)
                manifest = []
                page.use_manifest.connect(manifest.append)
                page.send_to_reconstruction()
                self.wait_for(lambda: page.worker is None)
                self.assertEqual(manifest, [str(page.job.directory / 'manifest.jsonl')])
                dialog = RotaryGeometryDialog(manifest[0])
                dialog.use_scan_angles()
                self.assertEqual(dialog.table.item(1, 2).text(), '5.0')
                dialog.close()
                page.open_job(page.job.directory / 'scan_job.json')
                self.wait_for(lambda: page.worker is None)
                self.assertFalse(page.start_button.isEnabled())
            finally:
                if page.worker is not None:
                    page.worker.cancel_event.set()
                    self.wait_for(lambda: page.worker is None)
                camera.shutdown()
                self.assertTrue(camera.wait(3000))
                # Disconnect closure slots before later tests process deferred Qt events.
                camera.state.disconnect()
                camera.frame.disconnect()
                self.app.processEvents()
                page.close()
                page.deleteLater()
                camera.deleteLater()
                self.app.processEvents()

    def test_reservation_blocks_parameter_changes_and_wrong_owner_release(self):
        from scanner_app.services import CameraWorker
        camera = CameraWorker(SessionStore(), lambda: {}, demo=True)
        camera.connected, camera.serial, camera.latest = True, 'TEST', (np.zeros((12, 16), np.uint8), {})
        plan = ScanPlan('demo', 'TEST', (16, 12), (0.,), 2000., 0.)
        camera.execute('scan_reserve', dict(plan=plan, job_id='owner'))
        with self.assertRaisesRegex(RuntimeError, '扫描任务使用'):
            camera.execute('parameters', dict(exposure=100, gain=2))
        with self.assertRaisesRegex(RuntimeError, '所有权'):
            camera.execute('scan_release', dict(job_id='wrong'))
        self.assertEqual(camera.exposure, 2000)
        self.assertEqual(camera.scan_owner, 'owner')
        camera.execute('scan_release', dict(job_id='owner'))
        self.assertIsNone(camera.scan_owner)

    def test_verified_scan_handoff_prefills_angles_and_rejects_changed_manifest(self):
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        from scanner_app.window import Workbench
        fixture = ScanTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        job = fixture.job
        cancel = Event()
        run_scan(job, Stage(), Camera(), cancel, lambda done, total, message: cancel.set() if done == 2 else None)
        with patch('scanner_app.window.CameraWorker.start'), patch('scanner_app.window.StageWorker.start'), patch.object(Workbench, 'start_demo'):
            window = Workbench(True, persist_work=False)
        try:
            scan, reconstruction = window.scan_page, window.reconstruction_page
            manifest = job.directory / 'manifest.jsonl'
            scan.loaded(job, job.committed())
            reconstruction.set_manifest(fixture.root / 'previous.jsonl')
            reconstruction.set_path(reconstruction.geometry_path, fixture.root / 'previous_geometry.json')
            scan.reconstruct_button.click()
            self.wait_for(lambda: scan.worker is None)
            self.assertEqual(window.pages.currentIndex(), window.RECONSTRUCTION_INDEX)
            self.assertEqual(reconstruction.manifest_path.text(), str(manifest))
            self.assertEqual(reconstruction.geometry_path.text(), '')
            self.assertIsNotNone(reconstruction.scan_manifest_sha256)
            reconstruction.set_path(reconstruction.laser_calibration_path, fixture.root / 'laser.json')
            angle_rows = []

            def inspect(dialog):
                angle_rows.extend(dialog.table.item(row, 2).text() for row in range(dialog.table.rowCount()))
                self.assertIn('演示合成角度', dialog.measurement.text())
                return dialog.Rejected

            with patch.object(RotaryGeometryDialog, 'exec_', inspect):
                reconstruction.geometry_button.click()
            self.assertEqual(angle_rows, ['0.0', '15.0'])
            saved_geometry = str(fixture.root / 'current_geometry.json')
            reconstruction.set_path(reconstruction.geometry_path, saved_geometry)
            scan.reconstruct_button.click()
            self.wait_for(lambda: scan.worker is None)
            self.assertEqual(reconstruction.geometry_path.text(), saved_geometry)
            with manifest.open('ab') as stream:
                stream.write(b'\n')
            with patch.object(reconstruction, 'show_error') as show_error:
                reconstruction.geometry_button.click()
                self.assertIn('在扫描核对后发生变化', show_error.call_args.args[0])
        finally:
            self.wait_for(lambda: window.session_catalog.worker is None)
            window.close()
            self.app.processEvents()

    def test_cropped_preview_blocks_scan_creation_and_camera_reservation(self):
        from scanner_app.services import CameraWorker
        from scanner_app.scan_page import ScanPage
        camera = CameraWorker(SessionStore(), lambda: {}, demo=True)
        page = ScanPage(camera, demo=True)
        self.addCleanup(page.close)
        gray = np.zeros((12, 16), np.uint8)
        meta = dict(serial='TEST', width=16, height=12, acquisition_window=dict(offset_px=[1, 0], size_px=[16, 12]))
        state = dict(connected=True, frame_available=True, serial='TEST', exposure_us=2000., gain_db=0.)
        camera.connected, camera.serial, camera.latest = True, 'TEST', (gray, meta)
        page.set_camera_state(state, meta)
        self.assertIn('裁剪图像', page.identity.text())
        self.assertFalse(page.create_button.isEnabled())
        plan = ScanPlan('demo', 'TEST', (16, 12), (0.,), 2000., 0.)
        with self.assertRaisesRegex(ValueError, '全幅'):
            camera.execute('scan_reserve', dict(plan=plan, job_id='owner'))
        self.assertIsNone(camera.scan_owner)
        meta['acquisition_window']['offset_px'] = [0, 0]
        page.set_camera_state(state, meta)
        self.assertTrue(page.create_button.isEnabled())
        camera.execute('scan_reserve', dict(plan=plan, job_id='owner'))
        self.assertEqual(camera.scan_owner, 'owner')

    def test_close_cancels_scan_before_camera_shutdown(self):
        from scanner_app.window import Workbench
        with tempfile.TemporaryDirectory() as directory, patch('serial.Serial', side_effect=AssertionError('No hardware')):
            window = Workbench(True)
            window.scan_page.root = directory
            window.sessions.root = Path(directory)
            try:
                self.wait_for(lambda: window.scan_page.create_button.isEnabled())
                window.scan_page.count.setValue(2)
                window.scan_page.settle.setValue(2.)
                window.scan_page.create_job()
                job = window.scan_page.job
                window.scan_page.start()
                self.wait_for(lambda: window.camera.scan_owner is not None)
                window.close()
                self.wait_for(lambda: not window.background_work_running())
                self.assertTrue(window.closing)
                self.assertIsNone(window.camera.scan_owner)
                self.assertEqual(job.committed(), [])
                self.assertTrue(list(job.directory.glob('attempt_*.jsonl')))
            finally:
                window.close()
                self.wait_for(lambda: not window.background_work_running())
                self.app.processEvents()


if __name__ == '__main__':
    unittest.main()
