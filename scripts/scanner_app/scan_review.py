"""Read-time scan verification before handing saved stations to reconstruction."""
import hashlib
from pathlib import Path

from .scan_job import ScanJob, job_lease
from .scan_history import read_scan_history
from .task_control import checkpoint


def control_snapshot(directory, cancel_event):
    result = {}
    for name, limit in (('scan_job.json', 2_000_000), ('session.json', 2_000_000),
                        ('manifest.jsonl', 64 * 1024 * 1024)):
        checkpoint(cancel_event)
        path = directory / name
        if not path.resolve().is_relative_to(directory):
            raise ValueError('扫描任务引用超出任务目录')
        if name == 'manifest.jsonl' and not path.exists():
            result[name] = None
            continue
        digest, size = hashlib.sha256(), 0
        with path.open('rb') as stream:
            while True:
                checkpoint(cancel_event)
                block = stream.read(1024 * 1024)
                if not block: break
                size += len(block)
                if size > limit: raise ValueError(f'{name} 超过任务核对大小上限')
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def review_scan(path, source, *, expected=None, expected_identity=None, cancel_event=None, progress=None):
    directory = Path(path).resolve().parent
    with job_lease(directory):
        before = control_snapshot(directory, cancel_event)
        job = ScanJob.load(directory / 'scan_job.json')
        if job.plan.source != source:
            raise ValueError('演示与硬件任务必须在各自窗口打开')
        if expected and (job.job_id != expected.job_id or job.plan != expected.plan):
            raise ValueError('任务文件与当前显示的计划不同，请重新打开任务后核对')
        if expected_identity is not None and (job.job_id,job.plan.digest) != tuple(expected_identity):
            raise ValueError('任务已不同于目录列表中的选择，请刷新任务库后重新打开')
        records = job.committed(cancel_event, progress)
        job.history = read_scan_history(job, cancel_event=cancel_event)
        checkpoint(cancel_event)
        if before != control_snapshot(directory, cancel_event):
            raise ValueError('任务文件或采集清单在核对期间变化，请重新核对')
        job.verified_manifest_sha256 = before['manifest.jsonl']
        return job, records
