"""Read persisted attempts without inferring completion from an incomplete journal."""
from datetime import datetime, timezone
import json
import os

from .task_control import checkpoint


STATUS_NAMES = dict(completed='完成', cancelled='已取消', failed='失败', stop_unverified='停止未确认',
                    recording_failed='记录写入失败', unfinished='结束记录缺失', invalid='记录无效')


def read_scan_history(job, *, cancel_event=None):
    history = []
    for path in job.directory.glob('attempt_*.jsonl'):
        checkpoint(cancel_event)
        try:
            with path.open('rb') as stream:
                entry = _parse_attempt(job, path, stream, os.fstat(stream.fileno()).st_size, cancel_event)
        except OSError as exc:
            import io
            entry = _parse_attempt(job, path, io.BytesIO(), 0, cancel_event)
            entry.update(status='invalid', error=str(exc))
        history.append(entry)
    checkpoint(cancel_event)
    return sorted(history, key=lambda entry: (entry['sort_time'], entry['path']), reverse=True)


def _parse_attempt(job, path, stream, size, cancel_event, events=None):
    entry = dict(path=str(path), started_utc='', sort_time=0., resume_from=None, committed=None,
                 status='unfinished', last_station=None, last_phase='', error='', cleanup_errors=[],
                 stop=None, incomplete_tail=False, identity='unknown')
    if events is not None: entry['events'] = events
    line_number = 0
    try:
        remaining = size
        if remaining > 20 * 1024 * 1024:
            raise ValueError('单次执行记录超过 20 MB')
        started = finished = False
        while remaining:
            checkpoint(cancel_event)
            line = stream.readline(min(remaining, 1024 * 1024 + 1))
            if not line:
                raise ValueError('记录在读取期间被截短')
            remaining -= len(line)
            if len(line) > 1024 * 1024:
                raise ValueError('单条事件超过 1 MB')
            if not line.endswith(b'\n'):
                entry['incomplete_tail'] = True
                break
            line_number += 1
            value = json.loads(line)
            if events is not None:
                events.append(dict(line=line_number, value=value))
            if not isinstance(value, dict) or finished:
                raise ValueError('结束事件之后仍有记录或事件格式无效')
            phase = value.get('phase')
            if not started:
                if phase != 'started' or value.get('plan_sha256') != job.plan.digest:
                    raise ValueError('执行记录与任务计划不匹配')
                if 'job_id' in value and value['job_id'] != job.job_id:
                    raise ValueError('执行记录属于另一个扫描任务')
                entry['identity'] = 'job_and_plan' if 'job_id' in value else 'plan_only'
                stamp = datetime.fromisoformat(value['utc'])
                if stamp.utcoffset() is None:
                    raise ValueError('执行开始时间缺少时区')
                resume = value['resume_from']
                if type(resume) is not int or not 0 <= resume < len(job.plan.angles_deg):
                    raise ValueError('起始站点无效')
                entry.update(started_utc=stamp.astimezone(timezone.utc).isoformat(), sort_time=stamp.timestamp(), resume_from=resume)
                started = True
            elif phase == 'started':
                raise ValueError('开始事件重复')
            if phase not in ('started', 'storage_checked', 'positioning', 'trigger_requested', 'committed', 'rejected_frame_preserved', 'finished'):
                raise ValueError('未知事件类型')
            if phase == 'storage_checked':
                if (any(type(value.get(key)) is not int or value[key] < 0
                        for key in ('free_bytes', 'required_bytes'))
                        or value.get('enough') is not True
                        or value['free_bytes'] < value['required_bytes']
                        or not isinstance(value.get('directory'), str)):
                    raise ValueError('存储容量检查记录无效')
                if 'station' in value and (type(value['station']) is not int
                        or not entry['resume_from'] <= value['station'] < len(job.plan.angles_deg)):
                    raise ValueError('容量检查站点超出任务范围')
            if phase in ('positioning', 'trigger_requested', 'committed'):
                station = value['station']
                if type(station) is not int or not entry['resume_from'] <= station < len(job.plan.angles_deg):
                    raise ValueError('事件站点超出任务范围')
                entry['last_station'] = station
            if phase == 'finished':
                status, committed = value['status'], value['committed']
                if (status not in ('completed', 'cancelled', 'failed', 'stop_unverified', 'recording_failed')
                        or type(committed) is not int or not entry['resume_from'] <= committed <= len(job.plan.angles_deg)
                        or type(value['total']) is not int or value['total'] != len(job.plan.angles_deg)
                        or (status == 'completed' and committed != value['total'])
                        or not isinstance(value.get('cleanup_errors', []), list)
                        or any(not isinstance(v, str) for v in value.get('cleanup_errors', []))
                        or (value.get('error') is not None and not isinstance(value['error'], str))
                        or (value.get('stop') is not None and not isinstance(value['stop'], dict))):
                    raise ValueError('结束状态或计数无效')
                entry.update(status=status, committed=committed, error=value.get('error') or '',
                             cleanup_errors=value.get('cleanup_errors', []), stop=value.get('stop'))
                finished = True
            entry['last_phase'] = phase
        if entry['incomplete_tail']:
            entry['status'] = 'unfinished'
            entry['error'] = '末行未完整；不据此判断执行结果或停止状态。'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        entry['status'] = 'invalid'
        entry['error'] = str(exc)
    return entry


def history_summary(history):
    if not history:
        return '未发现执行记录；已保存站点以原图清单核对结果为准。'
    last = history[0]
    text = f'历史执行 {len(history)} 次 · 最近可排序记录：{STATUS_NAMES[last["status"]]}'
    if last['last_station'] is not None:
        text += f' · 最后涉及第 {last["last_station"] + 1} 站'
    uncertain = sum(item['status'] in ('unfinished', 'invalid') for item in history)
    if uncertain:
        text += f'\n其中 {uncertain} 份记录无效或缺少结束记录，不能推断成功或停止状态。'
    if any(item['identity'] == 'plan_only' for item in history):
        text += '\n旧记录未包含任务标识，仅核对了计划与所在目录。'
    return text + '\n历史记录不是当前设备状态。'
