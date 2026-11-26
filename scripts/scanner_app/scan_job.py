"""Durable rotate/verify/settle/trigger/commit jobs, with explicit output-angle evidence.

Adapters own their devices. No P100S motion adapter is provided until output-angle
positioning is accepted. Motor encoder counts are never converted into table angles here.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json
import math
import os
from pathlib import Path
import time
from tempfile import TemporaryFile
from uuid import uuid4

import numpy as np
import cv2

from .core import SessionStore, utc_now
from .task_control import TaskCancelled, checkpoint
from .storage_capacity import require_capacity, scan_budget
from .camera_window import require_full_window
from .laser_capture import declared_laser, read_declared_laser


def check_scan_storage_writable(directory):
    """Probe raw storage and open the manifest for update without modifying it."""
    directory = Path(directory)
    raw = directory / 'raw'
    try:
        with TemporaryFile(mode='w+b', buffering=0, dir=raw) as stream:
            marker = b'Luma scan storage check\n'
            SessionStore._write_synced(stream, marker)
            stream.seek(0)
            if stream.read() != marker:
                raise OSError('临时文件回读不一致')
    except OSError as exc:
        raise OSError(f'扫描原图目录写入检查失败：{raw}。{exc}') from exc
    manifest = directory / 'manifest.jsonl'
    try:
        with manifest.open('r+b', buffering=0):
            pass
    except FileNotFoundError:
        pass  # The initial station creates the manifest.
    except OSError as exc:
        raise OSError(f'扫描清单无法以读写方式打开：{manifest}。{exc}') from exc


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf-8')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_job_json(path):
    # Bound the actual read, including files replaced or grown after a size check.
    with Path(path).open('rb') as stream: payload = stream.read(2_000_001)
    if len(payload) > 2_000_000: raise ValueError('扫描任务或会话头文件过大')
    value = json.loads(payload)
    if not isinstance(value, dict): raise ValueError('扫描任务或会话头必须是对象')
    return value


@dataclass(frozen=True)
class ScanPlan:
    source: str
    camera_serial: str
    image_size: tuple
    angles_deg: tuple
    exposure_us: float
    gain_db: float
    settle_s: float = .3
    angle_tolerance_deg: float = .05
    stability_deg: float = .01
    station_timeout_s: float = 30.
    laser_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'image_size', tuple(self.image_size))
        object.__setattr__(self, 'angles_deg', tuple(self.angles_deg))
        if self.laser_id is not None:
            object.__setattr__(self, 'laser_id', declared_laser('on', self.laser_id)['laser_id'])
        if self.source not in ('demo', 'hardware') or not isinstance(self.camera_serial, str) or not self.camera_serial.strip():
            raise ValueError('扫描计划缺少设备来源或相机序列号')
        if len(self.image_size) != 2 or any(type(v) is not int or not 1 <= v <= 65536 for v in self.image_size):
            raise ValueError('扫描计划图像尺寸无效')
        if not 1 <= len(self.angles_deg) <= 10000 or any(not finite(v) or abs(v) > 1e6 for v in self.angles_deg):
            raise ValueError('扫描站点角度无效')
        values = (self.exposure_us, self.gain_db, self.settle_s, self.angle_tolerance_deg,
                  self.stability_deg, self.station_timeout_s)
        if not all(finite(v) for v in values):
            raise ValueError('扫描参数必须为有限数值')
        if not (0 < self.exposure_us <= 1e7 and 0 <= self.gain_db <= 48
                and .1 <= self.settle_s < self.station_timeout_s <= 3600
                and 0 < self.stability_deg <= self.angle_tolerance_deg <= 180):
            raise ValueError('扫描时间、曝光或角度容差无效')

    @cached_property
    def digest(self):
        return hashlib.sha256(encoded(self.to_record())).hexdigest()

    def to_record(self):
        record = asdict(self)
        if self.laser_id is None:
            del record['laser_id']  # Preserve existing plan hashes and station bindings.
        return record


@contextmanager
def job_lease(directory):
    """Native process lock; a crash releases it without unsafe stale-lock deletion."""
    with (Path(directory) / '.scan.lock').open('a+b') as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('扫描任务已由另一个窗口运行') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class ScanJob:
    def __init__(self, directory, plan, job_id):
        self.directory, self.plan, self.job_id = Path(directory).resolve(), plan, job_id

    @classmethod
    def create(cls, plan, root=None):
        store = SessionStore(root)
        store.new(plan.source, title='逐站扫描' + (' · 演示' if plan.source == 'demo' else ''),
                  association='verified_station_capture')
        job = cls(store.directory, plan, uuid4().hex)
        value = dict(schema=1, job_id=job.job_id, created_utc=utc_now(), plan=plan.to_record(), plan_sha256=plan.digest)
        store._write_new(job.directory / 'scan_job.json', encoded(value), [])
        return job

    @classmethod
    def load(cls, path):
        return cls.describe(path)[0]

    @classmethod
    def describe(cls, path):
        path = Path(path)
        value = read_job_json(path)
        plan = ScanPlan(**value['plan'])
        job_id = value['job_id']
        if (value.get('schema') != 1 or value.get('plan_sha256') != plan.digest
                or not isinstance(job_id, str) or len(job_id) != 32
                or any(c not in '0123456789abcdef' for c in job_id)):
            raise ValueError('扫描任务版本或计划校验失败')
        header = read_job_json(path.parent / 'session.json')
        if header.get('source') != plan.source or header.get('association') != 'verified_station_capture':
            raise ValueError('扫描会话来源不一致')
        return cls(path.parent, plan, job_id), value, header

    def committed(self, cancel_event=None, progress=None):
        def signature(path):
            try:
                stat = path.stat()
            except FileNotFoundError:
                return None
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

        manifest = self.directory / 'manifest.jsonl'
        signatures = {manifest: signature(manifest)}
        records, interrupted = SessionStore().records(self.directory, cancel_event=cancel_event)
        if interrupted:
            raise ValueError('采集清单末尾存在中断写入，需核对后恢复；本任务不会自动覆盖原图')
        for index, record in enumerate(records):
            checkpoint(cancel_event)
            if progress: progress(index, len(records), f'核对第 {index + 1}/{len(records)} 站原图')
            self.station_context(record, index)
            path = (self.directory / record['image_relative_path']).resolve()
            if not path.is_relative_to(self.directory / 'raw') or path.suffix.lower() != '.png':
                raise ValueError('扫描原图路径超出会话')
            if path in signatures:
                raise ValueError(f'第 {index + 1} 站与其他站点引用同一原图')
            sidecar = path.with_suffix('.json')
            if not sidecar.resolve().is_relative_to(self.directory / 'raw'):
                raise ValueError(f'第 {index + 1} 站元数据路径超出会话')
            signatures[path] = signature(path)
            signatures[sidecar] = signature(sidecar)
            try:
                with sidecar.open('rb') as stream:
                    payload = stream.read(4 * 1024 * 1024 + 1)
                if len(payload) > 4 * 1024 * 1024:
                    raise ValueError('元数据超过 4 MiB')
                metadata = json.loads(payload)
                if not isinstance(metadata, dict):
                    raise ValueError('元数据必须为 JSON 对象')
                # Session copies resolve the absolute image path locally.
                identity = lambda value: {key: item for key, item in value.items() if key != 'image_path'}
                if identity(metadata) != identity(record):
                    raise ValueError('元数据与采集清单不一致')
            except (OSError, ValueError) as exc:
                raise ValueError(f'第 {index + 1} 站元数据未通过核对：{exc}') from exc
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    checkpoint(cancel_event)
                    digest.update(chunk)
            if digest.hexdigest() != record['image_sha256']:
                raise ValueError(f'第 {index + 1} 站原图缺失或哈希不符')
            if signature(path) != signatures[path]:
                raise ValueError(f'第 {index + 1} 站原图在核对期间变化，请重新核对')
        for path, previous in signatures.items():
            checkpoint(cancel_event)
            if signature(path) != previous:
                raise ValueError('扫描清单、元数据或原图在核对期间变化，请重新核对')
        if progress: progress(len(records), len(records), f'已核对 {len(records)} 站原图')
        return records

    def station_context(self, record, index):
        context = record.get('scan_context')
        validate_scan_context(context, record)
        settings = record.get('settings_readback')
        if (index >= len(self.plan.angles_deg) or context['job_id'] != self.job_id
                or context['station_index'] != index or context['plan_sha256'] != self.plan.digest
                or context['target_deg'] != self.plan.angles_deg[index] or record['source'] != self.plan.source
                or record.get('serial') != self.plan.camera_serial
                or (record.get('width'), record.get('height')) != self.plan.image_size
                or record.get('association') != 'verified_station_capture' or record.get('pixel_format') != 'Mono8'
                or record.get('stage_measured_output_deg') != context['measured_output_deg']
                or record.get('stage_command_deg') != context['target_deg']
                or not isinstance(settings, dict) or settings.get('ExposureTime') != self.plan.exposure_us
                or settings.get('Gain') != self.plan.gain_db):
            raise ValueError('站点记录与计划不一致或重复')
        if self.plan.laser_id is not None and read_declared_laser(record) != declared_laser('on', self.plan.laser_id):
            raise ValueError(f'第 {index + 1} 站激光标注与扫描计划不一致')
        return context


def validate_scan_context(value, metadata):
    """Validate persisted association independently of arbitrary camera metadata."""
    if not isinstance(value, dict) or value.get('schema') != 1:
        raise ValueError('缺少有效扫描站点证据')
    for key, length in (('job_id', 32), ('plan_sha256', 64), ('request_id', 32)):
        text = value.get(key)
        if not isinstance(text, str) or len(text) != length or any(c not in '0123456789abcdef' for c in text):
            raise ValueError('扫描站点标识无效')
    if type(value.get('station_index')) is not int or value['station_index'] < 0:
        raise ValueError('扫描站点编号无效')
    expected = 'synthetic' if metadata.get('source') == 'demo' else 'independent_measurement'
    if metadata.get('source') not in ('demo', 'hardware') or value.get('angle_source') != expected:
        raise ValueError('台面角度测量来源不匹配')
    for key in ('target_deg', 'measured_output_deg', 'tolerance_deg', 'stability_deg', 'settle_s'):
        if not finite(value.get(key)):
            raise ValueError('扫描角度或停稳证据无效')
    if not (0 < value['stability_deg'] <= value['tolerance_deg'] <= 180 and value['settle_s'] >= .1
            and abs(value['target_deg'] - value['measured_output_deg']) <= value['tolerance_deg']):
        raise ValueError('扫描目标未到达')
    samples = value.get('observations', [])
    if not isinstance(samples, list) or len(samples) < 4:
        raise ValueError('扫描缺少连续停稳证据')
    stamps, angles = [], []
    for sample in samples:
        angle, stamp = sample.get('output_deg'), sample.get('perf_counter_ns')
        if (not finite(angle) or type(stamp) is not int or stamp <= 0
                or sample.get('angle_source') != expected or sample.get('stationary') is not True
                or sample.get('disabled') is not True or sample.get('alarm') != 0
                or abs(angle - value['target_deg']) > value['tolerance_deg']):
            raise ValueError('扫描反馈未证明台面到位、撤能且无报警')
        stamps.append(stamp)
        angles.append(angle)
    trigger, received = metadata.get('trigger_perf_counter_ns'), metadata.get('received_perf_counter_ns')
    if (type(trigger) is not int or type(received) is not int
            or metadata.get('scan_request_id') != value['request_id']
            or any(b <= a or b - a > 500_000_000 for a, b in zip(stamps, stamps[1:]))
            or not stamps[-1] >= received >= trigger >= stamps[2]
            or trigger - stamps[0] < value['settle_s'] * 1e9
            or max(angles) - min(angles) > value['stability_deg']
            or value['measured_output_deg'] != angles[-1]):
        raise ValueError('扫描曝光时序或连续停稳窗口无效')


def save_rejected(job, candidate, reason, attempt):
    """Retain an acquired but uncommitted raw frame, outside the reconstruction manifest."""
    gray, metadata = candidate
    ok, pixels = cv2.imencode('.png', gray)
    if not ok:
        raise OSError('未通过帧的原图编码失败')
    directory = job.directory / 'rejected'
    directory.mkdir(exist_ok=True)
    path = directory / f'{attempt}_{uuid4().hex}.png'
    contents = pixels.tobytes()
    value = dict(reason=reason, captured_metadata=metadata, job_id=job.job_id, saved_utc=utc_now(),
                 image_sha256=hashlib.sha256(contents).hexdigest(), association='rejected_uncommitted_capture')
    # Keep the image even if its explanatory sidecar cannot be written.
    SessionStore()._write_new(path, contents, [])
    SessionStore()._write_new(path.with_suffix('.json'), encoded(value), [])
    return str(path)


def run_scan(job, stage, camera, cancel_event, on_progress=None):
    """Run/resume absolute output targets; commit only after fresh exposure and pose checks.

    stage.prepare(plan), move_to(target, deadline, cancel), observe(), stop_and_verify()
    camera.prepare(plan, job_id), request_capture(request_id)->Future, release()
    All adapters must bound their own I/O calls. Exclusive device ownership spans this run.
    """
    with job_lease(job.directory):
        # Reload under the lease before trusting a user-selected path or stale in-memory plan.
        disk_job = ScanJob.load(job.directory / 'scan_job.json')
        if disk_job.plan != job.plan or disk_job.job_id != job.job_id:
            raise ValueError('扫描任务已变化，请重新载入')
        records = job.committed(cancel_event)
        total = len(job.plan.angles_deg)
        if len(records) == total:
            return dict(status='data_complete', committed=total, total=total, job_path=str(job.directory / 'scan_job.json'))
        illumination = declared_laser('on', job.plan.laser_id) if job.plan.laser_id is not None else None
        attempt = uuid4().hex
        journal_path = job.directory / f'attempt_{attempt}.jsonl'
        store = SessionStore(job.directory.parent)
        store.directory, store.mode, store.count = job.directory, job.plan.source, len(records)
        status, error, stop, cleanup_errors = 'failed', None, None, []
        stage_touched = camera_touched = False
        outstanding = None
        candidate, candidate_committed = None, False
        frame_numbers = set()
        with journal_path.open('xb', buffering=0) as journal:
            def event(phase, **values):
                SessionStore._write_synced(journal, encoded(dict(utc=utc_now(), phase=phase, **values)) + b'\n')

            def progress(message):
                checkpoint(cancel_event, on_progress, len(records), total, message)

            try:
                event('started', job_id=job.job_id, plan_sha256=job.plan.digest, resume_from=len(records))
                progress('检查剩余站点存储空间')
                capacity = require_capacity(job.directory, scan_budget(job.plan.image_size, total - len(records)))
                event('storage_checked', **capacity)
                progress('验证原图目录和清单可写')
                check_scan_storage_writable(job.directory)
                progress('核对相机和定位能力')
                camera_touched = True
                camera.prepare(job.plan, job.job_id)
                stage_touched = True
                capability = stage.prepare(job.plan)
                if (capability.get('source') != job.plan.source
                        or capability.get('output_positioning_verified') is not True):
                    raise ValueError('当前转台尚未完成输出台面定角验收')
                for index in range(len(records), total):
                    candidate, candidate_committed = None, False
                    progress('检查剩余站点存储空间')
                    capacity = require_capacity(job.directory, scan_budget(job.plan.image_size, total - index))
                    event('storage_checked', station=index, **capacity)
                    target = job.plan.angles_deg[index]
                    deadline = time.monotonic() + job.plan.station_timeout_s

                    def observe():
                        checkpoint(cancel_event)
                        requested = time.perf_counter_ns()
                        sample = stage.observe()
                        now = time.perf_counter_ns()
                        stamp = sample.get('perf_counter_ns')
                        angle = sample.get('output_deg')
                        if time.monotonic() > deadline:
                            raise TimeoutError('站点定位或采集超时')
                        if (type(stamp) is not int or not requested <= stamp <= now
                                or now - requested > 500_000_000 or not finite(angle)
                                or sample.get('angle_source') != ('synthetic' if job.plan.source == 'demo' else 'independent_measurement')
                                or sample.get('disabled') is not True or sample.get('stationary') is not True
                                or sample.get('alarm') != 0 or abs(angle - target) > job.plan.angle_tolerance_deg):
                            raise ValueError('台面到位反馈无效、过期或存在报警')
                        return sample

                    progress(f'第 {index + 1}/{total} 站 · 定位至 {target:g}°')
                    event('positioning', station=index, target_deg=target)
                    stage.move_to(target, deadline, cancel_event)
                    progress(f'第 {index + 1}/{total} 站 · 等待停稳')
                    observations = []
                    while True:
                        sample = observe()
                        observations.append(sample)
                        angles = [s['output_deg'] for s in observations]
                        if max(angles) - min(angles) > job.plan.stability_deg:
                            observations = [sample]
                        if len(observations) >= 3 and (sample['perf_counter_ns'] - observations[0]['perf_counter_ns']) / 1e9 >= job.plan.settle_s:
                            break
                        if cancel_event.wait(.05):
                            raise TaskCancelled('扫描已取消')
                    request_id = uuid4().hex
                    progress(f'第 {index + 1}/{total} 站 · 拍照并核对位姿')
                    event('trigger_requested', station=index, request_id=request_id)
                    requested_ns = time.perf_counter_ns()
                    outstanding = camera.request_capture(request_id)
                    while not outstanding.done():
                        observations.append(observe())
                        if max(s['output_deg'] for s in observations) - min(s['output_deg'] for s in observations) > job.plan.stability_deg:
                            raise ValueError('曝光期间台面发生位移，本站原图不提交')
                        if cancel_event.wait(.05):
                            raise TaskCancelled('扫描已取消')
                    candidate = outstanding.result()
                    gray, metadata = candidate
                    outstanding = None
                    observations.append(observe())
                    trigger_ns = metadata.get('trigger_perf_counter_ns')
                    if type(trigger_ns) is not int or trigger_ns < requested_ns:
                        raise ValueError('相机返回的帧早于本次拍照请求')
                    if (metadata.get('source') != job.plan.source or metadata.get('serial') != job.plan.camera_serial
                            or (metadata.get('width'), metadata.get('height')) != job.plan.image_size
                            or metadata.get('pixel_format') != 'Mono8' or gray.dtype != np.uint8
                            or gray.shape != (job.plan.image_size[1], job.plan.image_size[0])
                            or metadata.get('settings_readback', {}).get('ExposureTime') != job.plan.exposure_us
                            or metadata.get('settings_readback', {}).get('Gain') != job.plan.gain_db):
                        raise ValueError('拍照设备、格式或曝光参数与扫描计划不一致')
                    require_full_window(metadata, job.plan.image_size)
                    if illumination is not None:
                        recorded = read_declared_laser(metadata)
                        if recorded is not None and recorded != illumination:
                            raise ValueError(f'第 {index + 1} 站激光标注与扫描计划不一致')
                        metadata = {**metadata, 'laser_capture': dict(illumination)}
                        candidate = gray, metadata
                    number = metadata.get('frame_number')
                    if type(number) is not int or number in frame_numbers:
                        raise ValueError('扫描相机返回重复或无效帧号')
                    frame_numbers.add(number)
                    context = dict(schema=1, job_id=job.job_id, plan_sha256=job.plan.digest,
                                   station_index=index, target_deg=target, request_id=request_id,
                                   measured_output_deg=observations[-1]['output_deg'],
                                   angle_source=observations[-1]['angle_source'], observations=observations,
                                   tolerance_deg=job.plan.angle_tolerance_deg, stability_deg=job.plan.stability_deg,
                                   settle_s=job.plan.settle_s)
                    validate_scan_context(context, metadata)
                    checkpoint(cancel_event)
                    record = store.save(gray, metadata, observations[-1], scan_context=context)
                    candidate_committed = True
                    records.append(record)
                    event('committed', station=index, frame_id=record['frame_id'], image_sha256=record['image_sha256'])
                    progress(f'已保存 {len(records)}/{total} 站')
                status = 'completed'
            except TaskCancelled as exc:
                status, error = 'cancelled', str(exc)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            finally:
                if outstanding is not None:
                    outstanding.cancel()
                if stage_touched:
                    try:
                        stop_requested = time.perf_counter_ns()
                        stop = stage.stop_and_verify()
                        if (stop.get('disabled') is not True or stop.get('stationary') is not True
                                or type(stop.get('perf_counter_ns')) is not int
                                or not stop_requested <= stop['perf_counter_ns'] <= time.perf_counter_ns()):
                            raise RuntimeError('停止末态未确认')
                        if stop.get('alarm') != 0 and status == 'completed':
                            status, error = 'failed', '停止末态存在报警'
                    except Exception as exc:
                        status = 'stop_unverified'
                        cleanup_errors.append(str(exc))
                if camera_touched:
                    try:
                        camera.release()
                    except Exception as exc:
                        if status == 'completed':
                            status = 'failed'
                        cleanup_errors.append('相机释放失败：' + str(exc))
                if outstanding is not None and outstanding.done() and not outstanding.cancelled():
                    try:
                        candidate = outstanding.result()
                    except Exception:
                        pass  # Acquisition failure is already in the job/camera journal.
                if candidate is not None and not candidate_committed:
                    try:
                        rejected = save_rejected(job, candidate, error or status, attempt)
                        event('rejected_frame_preserved', image_path=rejected)
                    except Exception as exc:
                        cleanup_errors.append('未通过帧保存失败：' + str(exc))
            result = dict(status=status, error=error, cleanup_errors=cleanup_errors, stop=stop,
                          committed=len(records), total=total, job_path=str(job.directory / 'scan_job.json'),
                          journal_path=str(journal_path))
            try:
                event('finished', **result)
            except OSError as exc:
                result['recording_error'] = str(exc)
                if status == 'completed':
                    result['status'] = 'recording_failed'
            return result


class DemoScanStage:
    """Synthetic output measurements, isolated from the serial-connected stage."""
    def __init__(self):
        self.angle = 0.

    def prepare(self, plan):
        if plan.source != 'demo':
            raise ValueError('演示转台不能执行硬件扫描')
        return dict(source='demo', output_positioning_verified=True)

    def move_to(self, target, deadline, cancel_event):
        checkpoint(cancel_event)
        self.angle = target

    def observe(self):
        return dict(output_deg=self.angle, angle_source='synthetic', perf_counter_ns=time.perf_counter_ns(),
                    disabled=True, stationary=True, alarm=0)

    def stop_and_verify(self):
        return self.observe()
