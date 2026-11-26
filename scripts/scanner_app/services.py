"""Single-owner device workers. UI threads never call SDK/serial handles."""
import ctypes as ct
from concurrent.futures import Future
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from p100s_internal_speed import FACTORY_TRIAL_RPM, FACTORY_TRIAL_SECONDS
from p100s_jog import DRIVE_LIMIT_PA, motion_lock_reason
from .core import ROOT, run_id, utc_now, image_statistics, detect_board, calibrate_intrinsics, SessionStore
from .motion_outcome import summarize_motion
from .task_control import TaskCancelled, checkpoint
from .camera_ranges import valid_bounds, range_error
from .camera_window import require_full_window


class DeviceWorker(QThread):
    state = pyqtSignal(dict)
    message = pyqtSignal(str, str)

    def __init__(self, demo=False):
        super().__init__()
        self.demo = demo
        self.device_lease = None
        self.commands = queue.PriorityQueue()
        self.sequence = 0
        self.submit_lock = threading.RLock()
        self.quit_event = threading.Event()

    def submit(self, action, priority=10, **values):
        with self.submit_lock:
            self.sequence += 1
            self.commands.put((priority, self.sequence, action, values))

    def shutdown(self):
        with self.submit_lock:
            self.quit_event.set()


class CameraWorker(DeviceWorker):
    frame = pyqtSignal(object, dict)
    discovery_completed = pyqtSignal(dict)
    saved = pyqtSignal(dict)
    session_created = pyqtSignal(dict)
    settings_completed = pyqtSignal(dict)
    capture_progress = pyqtSignal(dict)
    capture_completed = pyqtSignal(dict)
    capture_check_progress = pyqtSignal(str, str, int, int)
    capture_check_completed = pyqtSignal(dict)

    def __init__(self, sessions, stage_snapshot, demo=False):
        super().__init__(demo)
        self.sessions, self.stage_snapshot = sessions, stage_snapshot
        self.sdk = self.camera = None
        self.connected = self.live = False
        self.exposure, self.gain = 2000.0, 0.0
        self.serial = ""
        self.latest = None
        self.number = 0
        self.roi = None
        self.sdk_path = None
        self.sdk_version_raw = None
        self.failure_path = None
        self.scan_owner = None
        from .stereo_rig import StereoRig
        self.stereo = StereoRig(self)
        self.scan_previous_live = False
        self.parameter_ranges = {}
        self.parameters_read_utc = None

    def scan_request(self, action, **values):
        """Replies are completed only by the SDK-owning thread."""
        reply = Future()
        with self.submit_lock:
            if self.quit_event.is_set() or not self.isRunning():
                reply.set_exception(RuntimeError('相机工作线程未运行'))
                return reply
            self.submit(action, _reply=reply, **values)
        return reply

    def record_failure(self, action, exc):
        try:
            if self.failure_path is None:
                directory = ROOT / "results" / "workbench"
                directory.mkdir(parents=True, exist_ok=True)
                self.failure_path = directory / ("camera_failures_" + run_id() + ".jsonl")
            entry = {"utc": utc_now(), "action": action, "error": str(exc),
                     "source": "demo" if self.demo else "hardware", "serial": self.serial,
                     "last_verified_exposure_us": self.exposure, "last_verified_gain_db": self.gain,
                     "stage_state": self.stage_snapshot()}
            if action == 'capture':
                entry.update(capture_request_id=getattr(self, 'manual_capture_request', None),
                             capture_phase=getattr(self, 'manual_capture_phase', None),
                             save_uncertain=isinstance(exc, SessionStore.UnverifiedIndexWrite))
            with self.failure_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError) as logging_error:
            self.message.emit("error", "失败记录无法保存：" + str(logging_error))

    def emit_state(self, *, error=None):
        self.state.emit({"connected": self.connected, "live": self.live,
                         "stereo_serials": [d["serial"] for d, _ in self.stereo.devices],
                         "exposure_us": self.exposure, "gain_db": self.gain,
                         "serial": self.serial, "source": "demo" if self.demo else "hardware",
                         "parameter_ranges": dict(self.parameter_ranges), "parameters_read_utc": self.parameters_read_utc,
                         "frame_available": self.latest is not None, "error": error})

    def sdk_ready(self, path=None):
        from hikrobot_capture import load_sdk, DEFAULT_IMPORT, check
        if self.sdk is None:
            sdk_path = path or str(DEFAULT_IMPORT)
            sdk = load_sdk(sdk_path)
            initialize = getattr(sdk.MvCamera, "MV_CC_Initialize", None)
            if initialize:
                check(initialize(), "Initialize")
            self.sdk, self.sdk_path = sdk, sdk_path
            version = getattr(sdk.MvCamera, 'MV_CC_GetSDKVersion', None)
            if version:
                self.sdk_version_raw = int(version())

    def enumerate(self, sdk_path=None):
        if self.demo:
            descriptions = [{"serial": "DEMO-MONO-001", "model": "模拟黑白相机", "transport": "demo"}]
        else:
            from hikrobot_capture import enumerate_devices
            self.sdk_ready(sdk_path)
            _, descriptions = enumerate_devices(self.sdk)
        return descriptions

    def connect_camera(self, serial, exposure, gain, sdk_path=None):
        exposure, gain = self.validate_parameters(exposure, gain)
        self.disconnect_camera(notify=False)
        if not self.demo and self.device_lease:
            self.device_lease.acquire('camera')
        try:
            self._connect_camera_claimed(serial, exposure, gain, sdk_path)
        except Exception:
            self.disconnect_camera(notify=False)
            raise

    def _connect_camera_claimed(self, serial, exposure, gain, sdk_path=None):
        self.serial = serial
        if not self.demo:
            from hikrobot_capture import enumerate_devices, TriggerCamera
            self.sdk_ready(sdk_path)
            devices, descriptions = enumerate_devices(self.sdk)
            matching = [d for d in descriptions if d["serial"] == serial]
            if len(matching) != 1:
                raise RuntimeError("未找到唯一匹配的相机，请重新搜索设备")
            self.camera = TriggerCamera(self.sdk, devices, matching[0]["index"], exposure, gain)
            try:
                self.camera.__enter__()
                actual = self.read_camera_parameters()
                self.camera.settings.update(actual)
                exposure, gain = actual['ExposureTime'], actual['Gain']
            except Exception as exc:
                raise self.release_after_fault("打开相机失败", exc) from exc
        self.exposure, self.gain = exposure, gain
        self.connected = self.live = True
        if self.demo: self.demo_parameter_ranges()
        self.emit_state()
        self.message.emit("success", "相机已连接，软件触发预览开启")

    def disconnect_camera(self, *, notify=True):
        camera, self.camera = self.camera, None
        self.connected = self.live = False
        self.latest = None
        self.roi = None
        self.number = 0
        self.parameter_ranges = {}
        self.parameters_read_utc = None
        try:
            if camera is not None:
                errors = camera.close()
                if errors:
                    raise RuntimeError("相机释放异常：" + "；".join(errors))
            if self.device_lease:
                self.device_lease.release('camera')
        finally:
            if notify:
                self.emit_state()

    def release_after_fault(self, context, exc):
        detail = ""
        try:
            self.disconnect_camera(notify=False)
        except Exception as cleanup_error:
            self.record_failure("disconnect", cleanup_error)
            detail = "；" + str(cleanup_error)
        return RuntimeError(f"{context}：{exc}{detail}。请检查相机连接后重新连接。")

    @staticmethod
    def validate_parameters(exposure, gain):
        exposure, gain = float(exposure), float(gain)
        if not 1 <= exposure <= 1000000 or not 0 <= gain <= 48:
            raise ValueError("曝光或增益超出界面允许范围")
        return exposure, gain

    def read_camera_parameters(self):
        from hikrobot_capture import check
        values, ranges = {}, {}
        for key in ("ExposureTime", "Gain"):
            actual = self.sdk.MVCC_FLOATVALUE()
            check(self.camera.cam.MV_CC_GetFloatValue(key, actual), f"Read {key}")
            values[key] = actual.fCurValue
            ranges[key] = valid_bounds(getattr(actual, 'fMin', None), getattr(actual, 'fMax', None), actual.fCurValue)
        self.validate_parameters(values["ExposureTime"], values["Gain"])
        self.parameter_ranges = ranges
        self.parameters_read_utc = utc_now()
        return values

    def demo_parameter_ranges(self):
        self.parameter_ranges = dict(ExposureTime=dict(minimum=1., maximum=1000000.),
                                     Gain=dict(minimum=0., maximum=48.))
        self.parameters_read_utc = utc_now()

    def refresh_camera_parameters(self):
        if not self.connected: raise RuntimeError('请先连接相机')
        if self.demo:
            self.demo_parameter_ranges()
        else:
            try: actual = self.read_camera_parameters()
            except Exception as exc:
                raise self.release_after_fault('无法读回当前曝光和增益', exc) from exc
            self.camera.settings.update(actual)
            self.exposure, self.gain = actual['ExposureTime'], actual['Gain']
        self.emit_state()

    def set_camera_parameters(self, exposure, gain):
        from hikrobot_capture import check
        exposure, gain = self.validate_parameters(exposure, gain)
        if self.connected and not self.demo:
            try:
                previous = self.read_camera_parameters()
            except Exception as exc:
                raise self.release_after_fault("无法读回原有曝光和增益", exc) from exc
            invalid = range_error(self.parameter_ranges, exposure, gain)
            if invalid:
                self.camera.settings.update(previous)
                self.exposure, self.gain = previous['ExposureTime'], previous['Gain']
                raise ValueError(invalid + '；未写入参数，请调整输入后重试')
            try:
                for key, value in (("ExposureTime", exposure), ("Gain", gain)):
                    check(self.camera.cam.MV_CC_SetFloatValue(key, value), f"Write {key}")
                actual = self.read_camera_parameters()
            except Exception as exc:
                restore_errors = []
                for key, value in previous.items():
                    try:
                        check(self.camera.cam.MV_CC_SetFloatValue(key, value), f"Restore {key}")
                    except Exception as restore_error:
                        restore_errors.append(str(restore_error))
                try:
                    if self.read_camera_parameters() != previous:
                        raise RuntimeError("恢复后的参数读回与原值不符")
                except Exception as readback_error:
                    failure = "；".join([str(exc), *restore_errors, str(readback_error)])
                    raise self.release_after_fault("参数写入失败，无法确认原值已恢复", failure) from exc
                self.camera.settings.update(previous)
                self.exposure, self.gain = previous["ExposureTime"], previous["Gain"]
                raise RuntimeError("参数写入失败，已恢复并核对原曝光和增益：" + str(exc)) from exc
            self.camera.settings.update(actual)
            exposure, gain = actual["ExposureTime"], actual["Gain"]
        self.exposure, self.gain = exposure, gain
        if self.connected and self.demo: self.demo_parameter_ranges()
        self.emit_state()
        if self.connected:
            self.message.emit("success", "曝光与增益已应用" + ("（演示）" if self.demo else ""))
        else:
            self.message.emit("info", "已设置下次连接用的曝光与增益")

    def demo_frame(self):
        image = np.full((960, 1280), 22, np.uint8)
        for y in range(0, 960, 80):
            cv2.line(image, (0, y), (1280, y), 27, 1)
        for x in range(0, 1280, 80):
            cv2.line(image, (x, 0), (x, 960), 27, 1)
        board = np.full((590, 800), 172, np.uint8)
        for row in range(7):
            for col in range(10):
                cv2.rectangle(board, (70 + col * 66, 64 + row * 66),
                              (70 + (col + 1) * 66, 64 + (row + 1) * 66),
                              23 if (row + col) % 2 == 0 else 183, -1)
        phase = self.number / 55
        source = np.float32([[0, 0], [799, 0], [799, 589], [0, 589]])
        dest = np.float32([[230 + 20 * math.sin(phase), 170], [1050, 140 + 15 * math.cos(phase)],
                          [1090 - 18 * math.sin(phase), 790], [195, 810]])
        matrix = cv2.getPerspectiveTransform(source, dest)
        warped = cv2.warpPerspective(board, matrix, (1280, 960))
        mask = cv2.warpPerspective(np.full_like(board, 255), matrix, (1280, 960))
        image[mask > 0] = warped[mask > 0]
        cv2.line(image, (190, 730), (1090, 270), 244, 2, cv2.LINE_AA)
        cv2.line(image, (220, 280), (1080, 730), 230, 1, cv2.LINE_AA)
        factor = min(1.8, max(0.08, self.exposure / 2000)) * 10 ** (self.gain / 20)
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def acquire(self, *, publish=True):
        if not self.connected:
            raise RuntimeError("请先连接相机")
        started = time.monotonic()
        if self.demo:
            trigger_ns = time.monotonic_ns()
            trigger_perf_ns = time.perf_counter_ns()
            trigger_utc = utc_now()
            self.number += 1
            gray = self.demo_frame()
            metadata = {"width": 1280, "height": 960, "pixel_format": "Mono8",
                        "frame_number": self.number, "received_utc": utc_now(),
                        "trigger_sent_utc": trigger_utc, "trigger_monotonic_ns": trigger_ns,
                        "received_monotonic_ns": time.monotonic_ns(),
                        "trigger_perf_counter_ns": trigger_perf_ns,
                        "received_perf_counter_ns": time.perf_counter_ns(),
                        "settings_readback": {"ExposureTime": self.exposure, "Gain": self.gain}}
        else:
            try:
                # Allow sensor readout after a long requested exposure.
                timeout_ms = max(1000, math.ceil(self.exposure / 1000) + 500)
                pixels, metadata = self.camera.capture(timeout_ms=timeout_ms)
                gray = np.frombuffer(pixels, np.uint8).reshape(metadata["height"], metadata["width"]).copy()
            except Exception as exc:
                raise self.release_after_fault("相机采集失败，预览已停止", exc) from exc
        metadata.update(source="demo" if self.demo else "hardware", serial=self.serial,
                        acquisition_duration_ms=round((time.monotonic() - started) * 1000, 2))
        if not publish:
            return gray, metadata
        try:
            statistics = image_statistics(gray, self.roi)
        except ValueError:
            self.roi = None
            statistics = image_statistics(gray)
        first_frame = self.latest is None
        self.latest = (gray, metadata)
        if first_frame:
            self.emit_state()
        self.frame.emit(gray, {**metadata, "statistics": statistics})
        return gray, metadata

    def execute(self, action, values):
        if self.scan_owner is not None and action not in ('scan_capture', 'scan_release'):
            raise RuntimeError('相机由扫描任务使用，请先停止扫描')
        if action == 'stereo_search':
            return self.stereo.search(**values)
        if action == 'stereo_connect':
            return self.stereo.connect(**values)
        if action == 'stereo_close':
            return self.stereo.close()
        if action == 'stereo_read':
            return self.stereo.read()
        if action == 'stereo_preview':
            pair = self.stereo.read()
            if not values.get('corners'):
                return pair, None
            from stereo_board_preview import preview_frame
            return pair, [preview_frame(gray, meta) for gray, meta in pair]
        if action == 'stereo_save':
            from .stereo_data import capture_station
            return capture_station(self.stereo, **values)
        if self.stereo.stack is not None and (not self.demo or action == 'scan_reserve'):
            raise RuntimeError('双目相机使用中，请先在双目工作台断开')
        if action == 'scan_reserve':
            plan = values['plan']
            if (not self.connected or self.latest is None or self.serial != plan.camera_serial
                    or ('demo' if self.demo else 'hardware') != plan.source
                    or self.latest[0].shape != (plan.image_size[1], plan.image_size[0])
                    or self.exposure != plan.exposure_us or self.gain != plan.gain_db):
                raise ValueError('当前相机、图像尺寸或曝光参数与扫描计划不一致')
            require_full_window(self.latest[1], plan.image_size)
            self.scan_owner = values['job_id']
            self.scan_previous_live, self.live = self.live, False
            self.emit_state()
        elif action in ('scan_capture', 'scan_release'):
            if self.scan_owner != values['job_id']:
                # A failed reservation must not release another task's camera.
                if action == 'scan_release' and self.scan_owner is None:
                    return
                raise RuntimeError('相机扫描任务所有权不匹配')
            if action == 'scan_capture':
                gray, metadata = self.acquire()
                return gray, {**metadata, 'scan_request_id': values['request_id']}
            self.scan_owner = None
            self.live = self.scan_previous_live and self.connected
            self.emit_state()
        elif action == "enumerate":
            return self.enumerate(values.get("sdk_path"))
        elif action == "connect":
            self.connect_camera(**values)
        elif action == "disconnect":
            self.disconnect_camera()
        elif action == "live":
            if not self.connected:
                raise RuntimeError("请先连接相机")
            self.live = bool(values["enabled"])
            self.emit_state()
        elif action == "parameters":
            self.set_camera_parameters(values["exposure"], values["gain"])
        elif action == 'read_parameters':
            self.refresh_camera_parameters()
        elif action == "roi":
            self.roi = values.get("roi")
        elif action == 'new_session':
            # The same queue owns exposure, saving and session changes. A switch
            # cannot redirect a frame whose acquisition is already in progress.
            header = self.sessions.new('demo' if self.demo else 'hardware')
            self.session_created.emit(header)
        elif action == 'capture_check':
            from .camera_capture_check import run_camera_capture_check
            result = run_camera_capture_check(self, values,
                lambda phase, done, total: self.capture_check_progress.emit(values['request_id'], phase, done, total))
            if not self.connected and result.get('error'):
                self.emit_state(error=result['error'])
            return result
        elif action == "capture":
            from .laser_capture import read_declared_laser
            laser = read_declared_laser(values)
            self.manual_capture_phase = 'acquiring'
            self.capture_progress.emit(dict(request_id=values.get('capture_request_id'), phase='acquiring'))
            gray, metadata = self.acquire()
            metadata = {**metadata, 'capture_intent': {
                'add_to_calibration': values.get('add_to_calibration') is True,
                'request_id': values.get('capture_request_id')}}
            if laser is not None:
                metadata['laser_capture'] = dict(laser)
            self.manual_capture_phase = 'saving'
            self.capture_progress.emit(dict(request_id=values.get('capture_request_id'), phase='saving'))
            record = self.sessions.save(gray, metadata, self.stage_snapshot(), self.roi)
            self.emit_state()
            self.saved.emit(record)
            self.message.emit("success", f"已保存无损原图 · {Path(record['image_path']).name[:12]}")
            return record

    def run(self):
        next_frame = 0
        try:
            while not self.quit_event.is_set():
                try:
                    _, _, action, values = self.commands.get(timeout=0.025 if self.live else 0.1)
                    reply = values.pop('_reply', None)
                    settings_request = values.pop('_settings_request', None)
                    if reply is not None and not reply.set_running_or_notify_cancel():
                        continue
                    settings_error = None
                    capture_request = values.get('capture_request_id') if action == 'capture' else None
                    self.manual_capture_request = capture_request
                    self.manual_capture_phase = 'queued'
                    capture_uncertain = False
                    result = None
                    try:
                        result = self.execute(action, values)
                        if reply is not None:
                            reply.set_result(result)
                    except Exception as exc:
                        settings_error = str(exc) or type(exc).__name__
                        capture_uncertain = isinstance(exc, SessionStore.UnverifiedIndexWrite)
                        if reply is not None:
                            reply.set_exception(exc)
                        self.record_failure(action, exc)
                        self.message.emit("error", str(exc))
                        self.emit_state(error=str(exc))
                    finally:
                        if action == 'enumerate':
                            discovery = dict(devices=result, error=settings_error, completed_utc=utc_now(),
                                             source='demo' if self.demo else 'hardware')
                            if not self.demo:
                                from hikrobot_capture import DEFAULT_IMPORT
                                from .camera_discovery import ethernet_interfaces
                                discovery['sdk_path'] = self.sdk_path or values.get('sdk_path') or str(DEFAULT_IMPORT)
                                discovery['sdk_version_raw'] = self.sdk_version_raw
                                try:
                                    discovery['ethernet_interfaces'] = ethernet_interfaces()
                                except (OSError, RuntimeError) as exc:
                                    discovery['network_error'] = str(exc)
                            self.discovery_completed.emit(discovery)
                        if capture_request is not None:
                            self.capture_completed.emit(dict(request_id=capture_request,
                                completed_utc=utc_now(),
                                success=settings_error is None, error=settings_error, uncertain=capture_uncertain,
                                phase=self.manual_capture_phase, cancelled=False,
                                frame_id=result.get('frame_id') if isinstance(result, dict) else None,
                                image_path=result.get('image_path') if isinstance(result, dict) else None,
                                session_directory=str(self.sessions.directory) if self.sessions.directory else None))
                        if action == 'capture_check':
                            self.capture_check_completed.emit(result or dict(request_id=values['request_id'],
                                status='failed', requested_frames=values['count'], frames=[], error=settings_error))
                        if settings_request is not None:
                            self.settings_completed.emit(dict(request_id=settings_request,
                                success=settings_error is None, error=settings_error, connected=self.connected,
                                serial=self.serial, exposure_us=self.exposure, gain_db=self.gain))
                except queue.Empty:
                    pass
                if (not self.quit_event.is_set() and self.connected and self.live
                        and time.monotonic() >= next_frame):
                    try:
                        self.acquire()
                    except Exception as exc:
                        self.record_failure("preview", exc)
                        self.live = False
                        self.message.emit("error", str(exc))
                        self.emit_state(error=str(exc))
                    next_frame = time.monotonic() + (0.075 if self.demo else 0.20)
        finally:
            while True:
                try:
                    _, _, action, pending = self.commands.get_nowait()
                except queue.Empty:
                    break
                reply = pending.get('_reply')
                if reply is not None and not reply.done():
                    reply.set_exception(RuntimeError('相机工作线程正在关闭'))
                if pending.get('_settings_request') is not None:
                    self.settings_completed.emit(dict(request_id=pending['_settings_request'], success=False,
                        error='相机工作线程正在关闭', connected=False))
                if pending.get('capture_request_id') is not None:
                    self.capture_completed.emit(dict(request_id=pending['capture_request_id'], success=False,
                        completed_utc=utc_now(),
                        error='窗口关闭，尚未执行的采集请求已取消', phase='queued', cancelled=True, uncertain=False))
                if action == 'capture_check':
                    self.capture_check_completed.emit(dict(request_id=pending['request_id'], status='cancelled',
                        requested_frames=pending['count'], frames=[], error='窗口关闭，尚未执行验收'))
            self.scan_owner = None
            try:
                self.stereo.close()
            except Exception as exc:
                self.record_failure('stereo_close', exc)
            try:
                self.disconnect_camera()
            except Exception as exc:
                self.record_failure("disconnect", exc)
                self.message.emit("error", str(exc))
                self.emit_state(error=str(exc))
            sdk, self.sdk = self.sdk, None
            if sdk is not None:
                from hikrobot_capture import check
                finalize = getattr(sdk.MvCamera, "MV_CC_Finalize", None)
                if finalize:
                    try:
                        check(finalize(), "Finalize")
                    except Exception as exc:
                        self.record_failure("finalize", exc)
                        self.message.emit("error", str(exc))


STAGE_CONTROL_PA = (4, 21, 22, 24, 42, 53, *DRIVE_LIMIT_PA)
STAGE_VERIFIED_PA = tuple(sorted({2, 5, 6, 7, 8, 14, 40, 41, 95, *STAGE_CONTROL_PA}))
STAGE_PARAMETER_BLOCKS = ((2, 7), (14, 1), (21, 4), (34, 2), (40, 3), (53, 1), (95, 1))
VERIFIED_TRIAL_ACTIONS = ("verified_jog", "verified_zero")
CONTROL_MODE_ACTION = "switch_control_mode"
UNCONFIRMED_CONTROL_STATES = ("stop_unverified_use_physical_emergency_stop",
                              "restore_failed_motor_disable_verified", "control_mode_configuration_unverified")


class StageWorker(DeviceWorker):
    ports = pyqtSignal(list)
    completed = pyqtSignal(dict)
    telemetry = pyqtSignal(dict)
    parameter_snapshot = pyqtSignal(dict)

    def __init__(self, demo=False):
        super().__init__(demo)
        self.port = self.drive = self.journal = None
        self.port_name = None
        self.session_directory = None
        self.connected = False
        self.read_only = self.monitoring = False
        self.cancel = threading.Event()
        self.stop_pending = threading.Event()
        self.lock = threading.Lock()
        self.verified_profile = None
        self.verified_profile_error = None
        self.latest = {"connected": False, "source": "demo" if demo else "hardware",
                       "angle_deg": None, "qualification": False}
        self.demo_angle = 32.5
        if demo:
            from p100s_jog import factory_pa_defaults
            self.demo_parameters = factory_pa_defaults()
            self.demo_control_mode = 1

    def snapshot(self):
        with self.lock:
            return dict(self.latest)

    def communication_failure(self, exc):
        from .device_health import stage_connection_issue
        previous = self.snapshot()
        issue = stage_connection_issue(exc)
        # Preserve the last good sample as historical evidence, never as live feedback.
        historical = previous.get('last_good_feedback')
        if previous.get('feedback_valid'):
            historical = {key: previous.get(key) for key in
                          ('last_feedback_utc', 'speed_rpm', 'alarm', 'software_enable',
                           'mode', 'outputs', 'inputs', 'position_words', 'encoder_words')}
        self.emit_state(error=str(exc), connection_issue=issue, feedback_valid=False,
                        communication_failures=previous.get('communication_failures', 0) + 1,
                        last_good_feedback=historical, qualification=False,
                        verified_trial_ready=False, mode_switch_ready=False,
                        speed_rpm=None, alarm=None, software_enable=None, mode=None,
                        active_control_mode=None, raw=None, inputs=None, outputs=None,
                        position_words=None, encoder_words=None, angle_deg=None,
                        speed_command_raw=None, bus_voltage_raw=None)
        if previous.get('connection_issue') != issue:
            self.message.emit('error', issue['title'] + '：' + issue['guidance'] + ' 原始错误：' + str(exc))

    def motion_lock_reason(self):
        return None if self.demo else motion_lock_reason(ROOT / "configs" / "turntable_motion_guard.json")

    def short_pr_lock_reason(self):
        return None if self.demo else '原反向短步依赖旧限值，出厂限值下的短步待验收'

    def load_verified_profile(self):
        from p100s_factory_timed_trial import load_verified_trial
        profile = load_verified_trial(ROOT / "configs" / "turntable_motion_guard.json")
        if self.port_name.casefold() != profile["serial"]["port"].casefold():
            raise RuntimeError("当前串口与已验收的转台配置不一致")
        return profile

    def submit(self, action, priority=10, **values):
        if action in ("inspect", "position_inspect", "stage", "qualify", "execute", "short_pr", CONTROL_MODE_ACTION,
                      *VERIFIED_TRIAL_ACTIONS):
            if self.quit_event.is_set() or self.stop_pending.is_set() or self.snapshot().get("busy"):
                return
            if action != "inspect":
                self.cancel.clear()
            self.emit_state(busy=True, phase="checking")
        super().submit(action, priority, **values)

    def emit_state(self, **values):
        with self.lock:
            self.latest.update(values)
            self.latest["sampled_utc"] = utc_now()
            self.latest["source"] = "demo" if self.demo else "hardware"
            result = dict(self.latest)
        self.state.emit(result)

    def request_stop(self):
        self.cancel.set()
        if self.stop_pending.is_set():
            return
        self.stop_pending.set()
        self.emit_state(busy=True, phase="stop_requested")
        while True:
            try:
                self.commands.get_nowait()
            except queue.Empty:
                break
        self.submit("stop", priority=0)

    def shutdown(self):
        self.cancel.set()
        super().shutdown()

    def enumerate(self):
        if self.demo:
            items = [{"port": "DEMO", "description": "模拟转台 · 无硬件通信"}]
        else:
            import serial.tools.list_ports
            items = [{"port": p.device, "description": p.description}
                     for p in serial.tools.list_ports.comports()]
        self.ports.emit(items)

    def connect_stage(self, name, read_only=False, monitoring=False):
        self.disconnect_stage()
        if not self.demo and self.device_lease:
            self.device_lease.acquire('stage')
        try:
            self._connect_stage_claimed(name, read_only, monitoring)
        except Exception:
            self.disconnect_stage()
            raise

    def _connect_stage_claimed(self, name, read_only=False, monitoring=False):
        self.read_only = read_only
        if not self.demo:
            import serial
            from p100s_fault_snapshot import ReadOnlyDrive
            from p100s_jog import Journal
            from p100s_internal_speed import InternalDrive
            directory = ROOT / "results" / "workbench" / ("stage_" + run_id())
            directory.mkdir(parents=True, exist_ok=False)
            self.session_directory = directory
            self.journal = Journal(directory / "serial.jsonl")
            try:
                self.port = serial.Serial(name, 9600, bytesize=8, parity="N", stopbits=2,
                                          timeout=0.01, write_timeout=0.3)
                self.drive = (ReadOnlyDrive if read_only else InternalDrive)(self.port, self.journal)
                if self.drive.read(71, 3) != [1, 96, 0]:
                    raise RuntimeError("通信参数与站号1 / 9600 / 8N2不匹配")
            except Exception:
                # A timed-out handshake must release the handle. Otherwise the
                # failed GUI connection silently blocks subsequent diagnostics.
                # connected is still False, so cleanup sends no control writes.
                self.disconnect_stage()
                raise
        self.port_name = name
        self.connected = True
        self.monitoring = read_only or monitoring
        try:
            self.poll()
        except Exception:
            self.connected = False  # The first poll is part of the read-only handshake.
            self.disconnect_stage()
            raise
        self.emit_state(connected=True, port=name, read_only=read_only, monitoring=self.monitoring,
                        busy=False, qualification=False, error=None)
        self.message.emit("success", "转台已连接，开始只读监视")

    def disconnect_stage(self):
        if self.drive and self.connected and not self.read_only:
            try:
                from p100s_internal_speed import stop
                stop(self.drive, self.journal, verify_encoder=True, preserve_panel_reference=True)
            except Exception as exc:
                self.emit_state(control_recovery_required="stop_unverified_use_physical_emergency_stop")
                self.message.emit("error", "断开时停止状态未确认，请检查物理急停：" + str(exc))
        if self.port:
            self.port.close()
        if self.journal:
            self.journal.close()
        self.port = self.drive = self.journal = None
        self.port_name = None
        self.verified_profile = self.verified_profile_error = None
        self.connected = False
        self.read_only = self.monitoring = False
        if self.device_lease:
            self.device_lease.release('stage')
        self.emit_state(connected=False, busy=False, qualification=False,
                        read_only=False, monitoring=False, speed_rpm=None, angle_deg=None, software_enable=None,
                        alarm=None, mode=None, raw=None, position_words=None, encoder_words=None,
                        inputs=None, outputs=None, speed_command_raw=None, bus_voltage_raw=None, parameters={},
                        error=None, port=None, motion_outcome=None, stop_outcome=None, phase="idle",
                        operation_status=None, operation_failed=False, last_report=None,
                        verified_trial_ready=False, verified_trial_reason=None,
                        mode_switch_ready=False, mode_switch_reason=None, active_control_mode=None,
                        position_inspection=None)
        self.emit_state(feedback_valid=False, connection_issue=None, communication_failures=0,
                        last_feedback_utc=None, last_good_feedback=None)

    def read_position_configuration(self):
        from p100s_position import inspect_position_configuration
        if not self.connected:
            raise RuntimeError('请先连接转台')
        result = {'status': 'position_configuration_read_failed', 'parameter_writes': 0, 'motion_commands': 0}
        try:
            drive = self.drive
            if self.demo:
                from p100s_jog import factory_pa_defaults
                parameters = {**factory_pa_defaults(), 4: self.demo_control_mode,
                              12: 1, 13: 1, 14: 0, 15: 0, 16: 130, 18: 0, 55: 0, 57: 0}
                class DemoReadback:
                    def read(inner, address, count=1):
                        blocks = {0x200: [0, 1] + [0, 0, 1000] * 8, 0x100: [1, 2, 3, 4, 0, 0],
                                  0x10f: [0] * 5, 0x11e: [0, 0], 0x114: [18, 3, 5, 8, 18], 71: [1, 96, 0]}
                        return blocks[address][:count] if address in blocks else [parameters[address]]
                    def monitor(inner):
                        return dict(mode=self.demo_control_mode, alarm=0, speed_rpm=0, inputs=0,
                                    outputs=22 if self.demo_control_mode == 0 else 18,
                                    raw=[0] * 21, encoder_words=[0, 0])
                drive = DemoReadback()
            result = inspect_position_configuration(drive, cancel_event=self.cancel)
        except Exception as exc:
            result['error'] = str(exc)
        result.update(source='demo' if self.demo else 'hardware', sampled_utc=utc_now(), port=self.port_name)
        if self.session_directory:
            path = self.session_directory / (run_id() + '_position_configuration.json')
            try:
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                result['report_path'] = str(path)
            except OSError as exc:
                self.message.emit('error', '位置配置记录保存失败：' + str(exc))
        self.emit_state(position_inspection=result, busy=self.stop_pending.is_set(),
                        phase='stop_requested' if self.stop_pending.is_set() else 'idle')
        self.message.emit('warning' if result.get('error') or result.get('issues') else 'info',
                          '位置配置只读检查完成；未使能或触发运动。')

    def set_monitoring(self, enabled):
        if not self.connected:
            raise RuntimeError("请先连接转台")
        self.monitoring = enabled
        self.emit_state(monitoring=enabled)

    def record_telemetry(self, sample, new_trial=False):
        if not self.monitoring:
            return
        if self.demo:
            count = round(self.demo_angle * 90 / 360 * 131072)
            words = [count & 0xffff, (count >> 16) & 0xffff]
            raw = [sample['speed_rpm'] & 0xffff, *words, *words, 0, 0,
                   4 if sample['speed_rpm'] > 0 else 65532 if sample['speed_rpm'] < 0 else 0]
        else:
            raw = sample.get('raw', ())
        if len(raw) >= 8:
            from p100s_jog import signed16

            def signed_position(index):
                return (signed16(raw[index + 1]) << 16) | raw[index]

            self.telemetry.emit({'time': time.monotonic(), 'new_trial': new_trial,
                                 'position': signed_position(1),
                                 'command': signed_position(3), 'following_error': signed_position(5),
                                 'speed': signed16(raw[0]), 'torque': signed16(raw[7])})

    def read_parameters(self):
        if not self.connected:
            raise RuntimeError("请先连接转台")
        values = {}
        try:
            if self.demo:
                values = dict(self.demo_parameters)
            else:
                for start, count in ((0, 16), (16, 16), (32, 16), (48, 16), (64, 16), (80, 16), (96, 9)):
                    if self.quit_event.is_set() or not self.commands.empty():
                        raise InterruptedError("参数读取已中断，请重试")
                    values.update(enumerate(self.drive.read(start, count), start))
        except Exception as exc:
            self.parameter_snapshot.emit({'error': str(exc)})
            if not isinstance(exc, InterruptedError):
                self.communication_failure(exc)
        else:
            self.parameter_snapshot.emit({'values': values, 'sampled_utc': utc_now()})

    def demo_monitor(self, rpm=0):
        count = round(self.demo_angle * 90 / 360 * 131072)
        words = [count & 0xffff, (count >> 16) & 0xffff]
        return {"speed_rpm": rpm, "alarm": 0, "mode": self.demo_control_mode, "inputs": 0,
                "position_words": words, "encoder_words": [count & 0xffff, (count >> 16) & 1],
                "raw": [rpm & 0xffff, *words, *words, 0, 0, 0]}

    def poll(self, full=True):
        # A lightweight monitor read cannot revalidate parameters after a lost link.
        previous = self.snapshot()
        full = full or previous.get('feedback_valid') is not True
        if self.demo:
            monitor = self.demo_monitor()
            parameters = {address: self.demo_parameters[address] for address in STAGE_CONTROL_PA}
        else:
            monitor = self.drive.monitor()
            if full:
                observed = {address: value for start, count in STAGE_PARAMETER_BLOCKS
                            for address, value in enumerate(self.drive.read(start, count), start)}
                parameters = {address: observed[address] for address in STAGE_VERIFIED_PA}
            else:
                parameters = self.snapshot().get('parameters', {})
        trial_reason = mode_reason = None
        if self.read_only:
            trial_reason = mode_reason = "当前为只读连接"
        elif self.demo:
            if self.demo_control_mode == 0:
                trial_reason = "当前为位置模式"
        else:
            if full:
                try:
                    self.verified_profile = self.load_verified_profile()
                    self.verified_profile_error = None
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    self.verified_profile = None
                    self.verified_profile_error = str(exc)
            if self.verified_profile is None:
                trial_reason = mode_reason = self.verified_profile_error or "未找到实机验收配置"
            else:
                from p100s_control_mode import DISABLED_OUTPUTS, verified_control_mode_baselines

                expected = self.verified_profile["panel_registers"]
                mode = monitor.get("mode")
                idle = all(monitor.get(field) == 0 for field in
                           ("speed_rpm", "alarm", "inputs", "speed_command_raw"))
                profile_addresses = tuple(address for address in STAGE_VERIFIED_PA if address in expected)
                mismatches = [f"PA{a}={parameters.get(a, '未知')}（应为 {expected[a]}）"
                              for a in profile_addresses if parameters.get(a) != expected[a]]
                if mode == 0 and parameters.get(4) == 0:
                    trial_reason = "当前为位置模式，点动需切回速度模式。"
                elif mismatches:
                    trial_reason = "待机参数不匹配。 " + "、".join(mismatches)
                elif mode != 1:
                    trial_reason = "速度模式尚未生效。请核对驱动器运行模式。"
                elif monitor.get("outputs") != 18 or not idle:
                    trial_reason = "驱动器尚未确认撤能、零速和输入清零。"
                baselines = verified_control_mode_baselines(self.verified_profile)
                if not idle or mode not in DISABLED_OUTPUTS or monitor.get("outputs") != DISABLED_OUTPUTS[mode]:
                    mode_reason = "切换模式前需确认撤能、零速和输入清零。"
                elif parameters.get(14) != 0:
                    mode_reason = f"位置指令源 PA14={parameters.get(14, '未知')}（应为 0）。"
                elif not any(all(parameters.get(address) == candidate[address] for address in profile_addresses)
                             for candidate in baselines[mode]):
                    mode_reason = "当前模式的待机参数与已核对配置不一致。"
        self.record_telemetry(monitor)
        short_pr_lock = (self.short_pr_lock_reason() if full or self.demo else
                         self.snapshot().get('short_pr_lock_reason'))
        self.emit_state(**monitor, connected=True, parameters=parameters,
                        read_only=self.read_only, monitoring=self.monitoring,
                        software_enable=parameters[53], error=None,
                        feedback_valid=True, last_feedback_utc=utc_now(),
                        connection_issue=None, communication_failures=0,
                        motion_lock_reason=self.motion_lock_reason(),
                        short_pr_lock_reason=short_pr_lock,
                        verified_trial_ready=trial_reason is None, verified_trial_reason=trial_reason,
                        mode_switch_ready=mode_reason is None, mode_switch_reason=mode_reason,
                        active_control_mode=monitor.get("mode"),
                        angle_deg=self.demo_angle if self.demo else None)
        if previous.get('connection_issue'):
            self.message.emit('success', '转台通信已恢复，反馈与待机参数已重新读取；未自动启动运动。')

    def demo_move(self, rpm, seconds):
        start = time.monotonic()
        angle = self.demo_angle
        samples = []
        while time.monotonic() - start < seconds and not self.cancel.is_set():
            elapsed = time.monotonic() - start
            self.demo_angle = (angle + elapsed * rpm * 6 / 90) % 360
            monitor = self.demo_monitor(rpm)
            samples.append({"speed_rpm": rpm, "alarm": 0})
            self.emit_state(**monitor, software_enable=1, busy=True, angle_deg=self.demo_angle,
                            qualification=True, phase="moving", motion_elapsed=elapsed, motion_seconds=seconds)
            self.record_telemetry(monitor)
            time.sleep(0.06)
        self.emit_state(speed_rpm=0, software_enable=0, busy=self.stop_pending.is_set(), qualification=True)
        return {"status": "demo_motion_cancelled" if self.cancel.is_set() else "demo_motion_and_stop",
                "source": "demo", "requested_motor_rpm": rpm, "requested_seconds": seconds,
                "motion_samples": samples, "cleanup_stop": {"confirmed": True},
                "motion_interval_until_stop_attempt_s": min(seconds, time.monotonic() - start)}

    def operation(self, action, rpm=FACTORY_TRIAL_RPM, seconds=FACTORY_TRIAL_SECONDS, *, position_gain=40,
                  speed_gain=300, expected_origin=None, direction=1, site_confirmed=False, target_mode=None,
                  hold_probe=False, startup_compare=False, speed_integral_ms=300, reverse_torque_comparison=False,
                  pr_speed=4, position_filter_word=1000, pulses=192, speed_feedback_filter=100, feedforward_gain=0,
                  position_filter_type=0, acceleration_ms=100):
        if not self.connected:
            raise RuntimeError("请先连接转台")
        if self.read_only and action != "inspect":
            raise RuntimeError("当前连接为只读，请使用设备工作台的控制连接")
        if action in (*VERIFIED_TRIAL_ACTIONS, CONTROL_MODE_ACTION):
            if action == CONTROL_MODE_ACTION:
                if type(target_mode) is not int or target_mode not in (0, 1):
                    raise ValueError("仅支持速度模式或位置模式")
            elif (type(direction) is not int or direction not in (-1, 1)
                  or type(seconds) not in (int, float) or not .1 <= seconds <= 5.0):
                raise ValueError("验收点动仅支持正反向和 0.1–5 秒")
            if not self.demo and site_confirmed is not True:
                raise RuntimeError("开始前请确认当前行程和现场停机条件")
            if self.stop_pending.is_set():
                raise RuntimeError("正在停止，操作已取消")
            if not self.demo and self.snapshot().get("control_recovery_required"):
                raise RuntimeError("上次停机或模式配置未确认，请先复核驱动器状态")
            if action in VERIFIED_TRIAL_ACTIONS:
                if self.demo and self.demo_control_mode != 1:
                    raise RuntimeError("位置模式下请先切回速度模式")
                self.monitoring = True
                self.emit_state(monitoring=True)
        if action in ("qualify", "execute") and self.motion_lock_reason():
            raise RuntimeError(self.motion_lock_reason())
        if action == 'short_pr':
            reason = self.short_pr_lock_reason()
            if reason:
                raise RuntimeError(reason)
            self.monitoring = True
            self.emit_state(monitoring=True, short_pr_status='准备短步配置…')
        self.emit_state(busy=True)
        recovery = self.snapshot().get("control_recovery_required")
        if self.demo:
            if action == CONTROL_MODE_ACTION:
                self.demo_control_mode = target_mode
                result = {"status": "verified_control_mode_configured", "target_mode": target_mode, "source": "demo"}
            elif action == 'verified_jog':
                result = self.demo_move(direction * FACTORY_TRIAL_RPM, seconds)
            elif action == 'verified_zero':
                result = {"status": "demo_qualify", "source": "demo", "requested_motor_rpm": 0,
                          "zero_reference_enable_samples": [{"speed_rpm": 0, "alarm": 0}],
                          "cleanup_stop": {"confirmed": True}}
            elif action == "stop":
                result = {"status": "demo_stop", "stop": {"confirmed": True}}
            elif action == 'short_pr':
                self.demo_move(-pr_speed, pulses / 10000 * 60 / pr_speed)
                result = {'status': 'demo_short_pr', 'source': 'demo'}
            else:
                result = self.demo_move(rpm, seconds) if action == "execute" else {
                    "status": "demo_" + action, "source": "demo"}
        else:
            from p100s_internal_speed import run, stop
            first_sample = True

            def sample_received(sample, phase):
                nonlocal first_sample
                self.record_telemetry(sample, new_trial=phase == 'pr_preflight' or
                                      (action in VERIFIED_TRIAL_ACTIONS and first_sample))
                first_sample = False
                if action == 'short_pr':
                    phase_text = {'pr_preflight': '位置模式已就绪', 'pr_enabling': '核验使能反馈',
                                  'pr_moving': '短步进行中', 'pr_stopping': '撤能后快速读回',
                                  'pr_stopped': '已撤能，核对停稳'}
                    self.emit_state(**sample, phase=phase, busy=True,
                                    software_enable=int(bool(sample['outputs'] & 8)),
                                    short_pr_status=phase_text[phase])
                    return
                if self.stop_pending.is_set() and phase != "stopping":
                    phase = "stop_requested"
                self.emit_state(**sample, phase=phase, busy=True,
                                active_control_mode=sample.get("mode"),
                                motion_elapsed=sample.get("elapsed_s"), motion_seconds=seconds,
                                software_enable=(int(bool(sample["outputs"] & 8)) if "outputs" in sample
                                                 else None))
            if action == "stop":
                try:
                    result = {"status": "stopped_in_motor_feedback",
                              "stop": stop(self.drive, self.journal, sample_received,
                                           verify_encoder=True, preserve_panel_reference=True)}
                except Exception as exc:
                    result = {"status": "stop_unverified_use_physical_emergency_stop", "error": str(exc)}
            elif action in ("inspect", "stage"):
                result = run(self.drive, self.journal, on_sample=sample_received)
                if action == "inspect" and recovery and result.get("status") == "inspection_complete":
                    from p100s_control_mode import inspect_verified_control_idle
                    try:
                        result["recovery_readback"] = inspect_verified_control_idle(self.drive, self.load_verified_profile())
                    except (OSError, RuntimeError, ValueError) as exc:
                        result.update(status="control_recovery_check_failed", error=str(exc))
            elif action in VERIFIED_TRIAL_ACTIONS:
                from p100s_factory_timed_trial import run_verified_trial
                result = run_verified_trial(self.drive, self.journal, self.load_verified_profile(),
                                            direction=direction, seconds=seconds, cancel_event=self.cancel,
                                            on_sample=sample_received, check_only=action == "verified_zero")
            elif action == CONTROL_MODE_ACTION:
                from p100s_control_mode import configure_verified_control_mode
                result = configure_verified_control_mode(
                    self.drive, self.journal, self.load_verified_profile(), target_mode=target_mode,
                    cancel_event=self.cancel, on_sample=sample_received)
            elif action == 'short_pr':
                from .servo_pr import reverse_pr_step
                result = reverse_pr_step(self.port, self.journal, self.cancel, sample_received,
                                         position_gain=position_gain, speed_gain=speed_gain,
                                         expected_origin=expected_origin, hold_probe=hold_probe,
                                         startup_compare=startup_compare, speed_integral_ms=speed_integral_ms,
                                         reverse_torque_comparison=reverse_torque_comparison, pr_speed=pr_speed,
                                         position_filter_word=position_filter_word, pulses=pulses,
                                         speed_feedback_filter=speed_feedback_filter, feedforward_gain=feedforward_gain,
                                         position_filter_type=position_filter_type, acceleration_ms=acceleration_ms)
            elif action in ("qualify", "execute"):
                if rpm not in (-FACTORY_TRIAL_RPM, FACTORY_TRIAL_RPM):
                    raise ValueError("界面短时试转给定为 ±100 电机 rpm")
                result = run(self.drive, self.journal, execute=True, rpm=rpm, seconds=seconds,
                             preserve_factory_limits=True, cancel_event=self.cancel,
                             on_sample=sample_received, check_only=action == "qualify")
            else:
                raise ValueError("未知转台操作")
            path = self.session_directory / (run_id() + "_" + action + ".json")
            result.update(action=action, source="hardware", port=self.port_name or self.latest.get("port"))
            try:
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                result["report_error"] = str(exc)
                self.message.emit("error", "操作记录保存失败：" + str(exc))
            else:
                result["report_path"] = str(path)
        result.update(action=action, source="demo" if self.demo else "hardware")
        status = result.get("status", "failed")
        if status in UNCONFIRMED_CONTROL_STATES:
            recovery = status
        elif result.get("recovery_readback"):
            recovery = None
        good = status in ("motion_and_stop_verified_in_motor_feedback", "demo_motion_and_stop",
                          "stopped_in_motor_feedback", "demo_stop", "enable_link_qualified_without_jog",
                          "demo_qualify", "demo_inspect", "inspection_complete",
                          "motor_motion_and_stop_verified", "zero_reference_enable_and_stop_verified",
                          "cancelled_and_stop_verified", "cancelled_before_motion", 'pr_motor_target_verified', 'demo_short_pr',
                          'pr_hold_observation_complete', 'pr_startup_observation_complete',
                          'verified_control_mode_configured', 'demo_motion_cancelled')
        message = {
            "enable_qualification_failed": "使能后通信检查未通过，未触发运动",
            "staged_disabled_manual_power_cycle_required": "低速参数已写入，使能关闭；请核对模式是否需要重上电",
            "motion_and_stop_verified_in_motor_feedback": "电机反馈确认转动并停止；输出台面角度仍待标定",
            "stop_unverified_use_physical_emergency_stop": "停止未能确认，请立即使用物理急停",
            "stopped_in_motor_feedback": "已取消使能，速度反馈为零",
            "motor_motion_and_stop_verified": "已确认电机转动并停止，全程无报警",
            "zero_reference_enable_and_stop_verified": "零速使能检查通过，已取消使能并确认停止",
            "cancelled_and_stop_verified": "试转已取消，停止和关闭使能已确认",
            "cancelled_before_motion": "已取消，未发送点动指令",
            "stop_verified_but_no_motion_observed": "已确认停止，但本轮未检测到非零转速",
            "inspection_complete": "状态读取完成，没有写入运动指令",
            'pr_motor_target_verified': '反向短步完成，电机反馈到位并已停稳',
            'pr_hold_observation_complete': 'HOLD 试验完成，已撤能，查看释放反馈',
            'pr_startup_observation_complete': '起步观测结束，已撤能，查看转矩和位置曲线',
            'pr_lag_stop': '持续落后保护触发，已撤能停稳，未到目标',
            'pr_protected_stop': '短步提前停止，查看试验记录',
            'pr_restore_unverified': '未能确认原配置恢复，暂停试转',
            'restore_failed_motor_disable_verified': '已撤能，原面板配置恢复未确认',
            'demo_qualify': '模拟零速使能检查完成',
            'demo_motion_and_stop': '模拟点动已结束',
            'demo_motion_cancelled': '点动已取消',
            'demo_stop': '模拟转台已停止',
            'demo_inspect': '已读取模拟状态',
            'demo_short_pr': '模拟反向短步完成',
            'verified_control_mode_configured': (
                f"{'模拟转台' if self.demo else '驱动器'}已切换至{'速度' if target_mode == 1 else '位置'}模式，保持撤能"),
            'control_mode_configuration_unverified': '模式切换未确认，请核对面板后重新读取状态',
            'control_mode_configuration_failed': '模式切换未开始',
            'control_recovery_check_failed': '撤能待机状态未通过复核',
        }.get(status, result.get("error") or result.get("cleanup_error") or status)
        detail = result.get("cleanup_error") or result.get("error")
        if not good and status != 'pr_lag_stop' and detail and detail not in message:
            message += "：" + detail
        self.message.emit("success" if good else "error", message)
        if action == 'short_pr':
            self.emit_state(short_pr_status=message, short_pr_result=status)
        if action == "stop":
            self.stop_pending.clear()
        poll_state = {}
        try:
            self.poll()
        except Exception as exc:
            poll_state = {"error": str(exc), "verified_trial_ready": False, "mode_switch_ready": False,
                          "speed_rpm": None}
            self.communication_failure(exc)
        if status == "stopped_in_motor_feedback" and recovery == "stop_unverified_use_physical_emergency_stop":
            recovery = None
        outcomes = {}
        if action in VERIFIED_TRIAL_ACTIONS:
            outcomes["motion_outcome"] = summarize_motion(result, message)
            outcomes["stop_outcome"] = None
        elif action == "stop":
            outcomes["stop_outcome"] = summarize_motion(result, message)
        self.emit_state(busy=self.stop_pending.is_set(),
                        qualification=good and not poll_state and action in ("qualify", "execute", *VERIFIED_TRIAL_ACTIONS),
                        operation_status=status, operation_failed=not good, control_recovery_required=recovery,
                        phase="stop_requested" if self.stop_pending.is_set() else "idle",
                        last_report=result.get("report_path"), **outcomes, **poll_state)
        self.completed.emit(result)

    def run(self):
        next_poll = 0
        next_full = 0
        try:
            while not self.quit_event.is_set():
                try:
                    _, _, action, values = self.commands.get(timeout=0.05)
                    try:
                        if action == "enumerate": self.enumerate()
                        elif action == "connect":
                            self.connect_stage(values["port"], values.get("read_only", False), values.get("monitoring", False))
                        elif action == "disconnect": self.disconnect_stage()
                        elif action == "monitor": self.set_monitoring(values["enabled"]); next_poll = 0
                        elif action == "monitor_parameters": self.read_parameters()
                        elif action == "position_inspect": self.read_position_configuration()
                        else: self.operation(action, **values)
                    except Exception as exc:
                        if action == "stop":
                            self.stop_pending.clear()
                        self.emit_state(busy=self.stop_pending.is_set(), qualification=False, error=str(exc))
                        if action == 'connect':
                            self.communication_failure(exc)
                        else:
                            self.message.emit("error", str(exc))
                except queue.Empty:
                    pass
                if self.connected and time.monotonic() >= next_poll:
                    try:
                        full = not self.monitoring or time.monotonic() >= next_full
                        self.poll(full=full)
                        if full:
                            next_full = time.monotonic() + 1.5
                    except Exception as exc:
                        self.communication_failure(exc)
                        if self.monitoring:
                            self.telemetry.emit({'time': time.monotonic(), 'gap': True})
                        next_poll = time.monotonic() + 1.0
                    else:
                        next_poll = time.monotonic() + (0.05 if self.monitoring else 1.0 if self.demo else 1.5)
        finally:
            self.disconnect_stage()


class AnalysisWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    result = pyqtSignal(dict)
    error = pyqtSignal(str)
    saved_unverified = pyqtSignal(dict, str)

    def __init__(self, action, data):
        super().__init__()
        self.action, self.data = action, data
        self.cancel_event = threading.Event()

    def run(self):
        committed = None
        try:
            if self.action == 'import':
                from .image_import import import_image_records
                result = import_image_records(**self.data, cancel_event=self.cancel_event,
                                              on_progress=self.progress.emit)
            elif self.action == 'session_import':
                from .session_review import import_session_selection
                result = import_session_selection(self.data['directory'], self.data['selected'],
                    cancel_event=self.cancel_event, on_progress=self.progress.emit)
                result.update(mode=self.data['mode'], expected_dataset=self.data['expected_dataset'])
            elif self.action == 'dataset_inspect':
                from .dataset_inspection import inspect_dataset
                result = inspect_dataset(**self.data, cancel_event=self.cancel_event,
                                         on_progress=self.progress.emit)
                checkpoint(self.cancel_event)
            elif self.action == "detect":
                from .core import detect_circle_grid
                checkpoint(self.cancel_event, self.progress.emit, message='检测标定特征')
                gray, columns, rows, *target = self.data
                target_type = target[0] if target else 'checkerboard'
                detectors = {'checkerboard': detect_board, 'symmetric_circle_grid': detect_circle_grid}
                if target_type not in detectors:
                    raise ValueError('不支持的标定板类型')
                result = detectors[target_type](gray, columns, rows)
                result['target_type'] = target_type
                checkpoint(self.cancel_event)
            else:
                result = calibrate_intrinsics(**self.data, cancel_event=self.cancel_event, on_progress=self.progress.emit)
                committed = result
                from .saved_result import bind_intrinsics_result
                checkpoint(self.cancel_event)
                result = bind_intrinsics_result(result)
                checkpoint(self.cancel_event)
            self.result.emit(result)
        except TaskCancelled:
            if committed is not None: self.saved_unverified.emit(committed, '写出后的核对已取消')
            else: self.cancelled.emit()
        except Exception as exc:
            if committed is not None: self.saved_unverified.emit(committed, str(exc) or type(exc).__name__)
            else: self.error.emit(str(exc))
