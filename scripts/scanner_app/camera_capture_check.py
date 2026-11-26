"""Verify software triggers and persisted Mono8 frames without operating the stage."""
from pathlib import Path
import time

import numpy as np

from .camera_window import require_full_window
from .core import SessionStore, utc_now
from .diagnostics import write_diagnostics
from .session_audit import audit_session
from .storage_capacity import require_capacity, scan_budget
from .task_control import TaskCancelled


MAX_FRAMES = 100


def run_camera_capture_check(worker, request, progress):
    count, cancel = request['count'], request['cancel_event']
    source = 'demo' if worker.demo else 'hardware'
    report = dict(schema=1, kind='luma_camera_capture_check', request_id=request['request_id'],
                  source=source, camera_serial=request['serial'], requested_frames=count,
                  started_utc=utc_now(), status='failed', phase='prepare', frames=[], error=None,
                  save_uncertain=False, session_directory=None, file_verification=None,
                  image_size=list(request['size']), exposure_us=request['exposure_us'], gain_db=request['gain_db'])
    store = SessionStore(worker.sessions.root)
    frames, frame_numbers = report['frames'], set()
    expected = request['serial'], request['exposure_us'], request['gain_db']
    size = tuple(request['size'])

    def check_cancel():
        if cancel.is_set() or worker.quit_event.is_set():
            raise TaskCancelled('已停止连续采集')

    def read_parameters():
        if not worker.connected or worker.serial != expected[0]:
            raise ValueError('当前连接的相机与验收请求不符')
        worker.refresh_camera_parameters()
        report['parameter_readback_' + ('before' if report['phase'] == 'prepare' else 'after')] = dict(
            exposure_us=worker.exposure, gain_db=worker.gain, read_utc=worker.parameters_read_utc)
        if (worker.serial, worker.exposure, worker.gain) != expected:
            raise ValueError('曝光或增益读回已变化，请核对当前值后重新验收')

    try:
        check_cancel()
        if type(count) is not int or not 2 <= count <= MAX_FRAMES:
            raise ValueError(f'验收帧数必须在 2–{MAX_FRAMES} 之间')
        read_parameters()
        if worker.latest is None or worker.latest[0].shape != (size[1], size[0]):
            raise ValueError('当前预览尺寸与验收请求不符，请重新取得全幅预览帧')
        require_full_window(worker.latest[1], size)
        require_capacity(store.root, scan_budget(size, count))
        store.new(source, '相机连续采集验收')
        report['session_directory'] = str(store.directory)
        for index in range(count):
            check_cancel()
            report['phase'] = 'capture'
            progress('capture', index, count)
            requested = time.perf_counter_ns()
            gray, metadata = worker.acquire(publish=False)
            now = time.perf_counter_ns()
            check_cancel()
            settings = metadata.get('settings_readback', {})
            if (metadata.get('source') != source or metadata.get('serial') != expected[0]
                    or (metadata.get('width'), metadata.get('height')) != size
                    or metadata.get('pixel_format') != 'Mono8' or gray.dtype != np.uint8
                    or gray.shape != (size[1], size[0])
                    or (settings.get('ExposureTime'), settings.get('Gain')) != expected[1:]):
                raise ValueError('相机、Mono8 图像尺寸或采集参数与验收请求不符')
            require_full_window(metadata, size)
            number = metadata.get('frame_number')
            trigger, received = (metadata.get(name) for name in ('trigger_perf_counter_ns', 'received_perf_counter_ns'))
            if (type(number) is not int or number < 0 or number in frame_numbers
                    or type(trigger) is not int or type(received) is not int
                    or not requested <= trigger <= received <= now):
                raise ValueError('相机返回重复帧号或无效触发时间，当前帧未保存')
            report['phase'] = 'save'
            progress('save', index, count)
            check_cancel()
            record = store.save(gray, {**metadata, 'capture_check_id': request['request_id'],
                                       'capture_check_frame': index + 1}, worker.stage_snapshot())
            frames.append(dict(frame_id=record['frame_id'], frame_number=number, image_sha256=record['image_sha256'],
                               trigger_to_receive_ms=round((received - trigger) / 1e6, 3)))
            frame_numbers.add(number)
        report['phase'] = 'readback'
        check_cancel()
        read_parameters()
        report['status'] = 'captured'
    except TaskCancelled as exc:
        report.update(status='cancelled', error=str(exc))
    except Exception as exc:
        report.update(error=str(exc) or type(exc).__name__,
                      save_uncertain=isinstance(exc, SessionStore.UnverifiedIndexWrite))

    if store.directory is not None:
        progress('verify', len(frames), count)
        try:
            audit = audit_session(store.directory)
            expected_files = {frame['frame_id']: frame['image_sha256'] for frame in frames}
            actual_files = {row['frame_id']: row['actual_sha256'] for row in audit['rows'] if row['status'] == 'checked'}
            verified = (not audit['changed'] and not audit['interrupted'] and not audit['manifest_error']
                        and len(audit['rows']) == audit['complete_records'] == len(frames)
                        and actual_files == expected_files)
            report['file_verification'] = dict(passed=verified, checked_frames=len(actual_files),
                                               complete_records=audit['complete_records'],
                                               manifest_error=audit['manifest_error'],
                                               interrupted=audit['interrupted'], changed=audit['changed'])
        except (OSError, ValueError) as exc:
            report['file_verification'] = dict(passed=False, error=str(exc))
        if report['status'] == 'captured':
            if report['file_verification']['passed']:
                report.update(status='passed', phase='complete')
            else:
                report.update(status='failed', phase='verify', error='原图、配对元数据或清单回读核对未通过')
    if frames:
        durations = [frame['trigger_to_receive_ms'] for frame in frames]
        report['trigger_to_receive_ms'] = dict(minimum=min(durations), maximum=max(durations))
    report['completed_utc'] = utc_now()
    if store.directory is not None:
        path = Path(store.directory) / 'camera_capture_check.json'
        try:
            write_diagnostics(path, report)
        except (OSError, ValueError) as exc:
            report['report_error'] = str(exc)
        else:
            report['report_path'] = str(path)
    return report
