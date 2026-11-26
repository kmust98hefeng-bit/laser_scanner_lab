"""Read-only scan task headers. Catalog entries never certify captures or device state."""
from datetime import datetime, timezone
from pathlib import Path
from .scan_job import ScanJob
from .task_control import checkpoint

MAX_ENTRIES = 10000


def signature(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def list_scan_jobs(root, *, cancel_event=None, progress=None):
    root = Path(root).resolve(); checkpoint(cancel_event)
    if not root.exists():
        return dict(root=str(root), rows=[], skipped_links=0, read_utc=datetime.now(timezone.utc).isoformat())
    entries=[]
    for entry in root.iterdir():
        checkpoint(cancel_event)
        if len(entries)>=MAX_ENTRIES: raise ValueError('目录项超过 10,000 个，请选择更小的任务父目录')
        entries.append(entry)
    rows=[]; skipped=0
    for index,directory in enumerate(sorted(entries)):
        checkpoint(cancel_event)
        if progress and index%10==0:progress(index,len(entries),'读取扫描任务目录摘要')
        if not directory.is_dir(): continue
        if directory.is_symlink() or directory.resolve() != directory:
            skipped+=1;continue
        path=directory/'scan_job.json'
        if not path.exists():continue
        row=dict(path=str(path),directory=str(directory),title=directory.name,created_utc='',source='unknown',
                 camera='',stations=None,job_id='',plan_sha256='',valid=False,error='',sort_time=float('-inf'))
        try:
            controls=(path,directory/'session.json')
            if any(p.resolve().parent!=directory.resolve() for p in controls):raise ValueError('任务头引用超出任务目录')
            before=[signature(p) for p in controls]
            job,value,header=ScanJob.describe(path)
            checkpoint(cancel_event)
            if before!=[signature(p) for p in controls]:raise ValueError('任务头在读取期间变化，请刷新')
            created=value.get('created_utc')
            try:
                if not isinstance(created,str) or datetime.fromisoformat(created).utcoffset() is None:created=''
                else:row['sort_time']=datetime.fromisoformat(created).timestamp()
            except (ValueError,OverflowError,OSError):created=''
            title=header.get('title')
            row.update(title=title[:512] if isinstance(title,str) else directory.name,created_utc=created,
                       source=job.plan.source,camera=job.plan.camera_serial[:512],stations=len(job.plan.angles_deg),
                       job_id=job.job_id,plan_sha256=job.plan.digest,valid=True)
        except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError) as exc:
            row['error']=(str(exc) or type(exc).__name__)[:2048]
        rows.append(row)
    rows.sort(key=lambda row:(row['sort_time'],row['directory']),reverse=True)
    for row in rows:row.pop('sort_time')
    checkpoint(cancel_event,progress,len(entries),len(entries),'扫描任务摘要读取完成')
    return dict(root=str(root),rows=rows,skipped_links=skipped,read_utc=datetime.now(timezone.utc).isoformat())
