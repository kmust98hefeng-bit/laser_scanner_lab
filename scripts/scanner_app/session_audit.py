"""Read-only inventory of committed and unlisted workbench raw files."""
import hashlib
import json
from pathlib import Path

from .core import utc_now
from .session_review import read_session
from .task_control import checkpoint


def signature(path):
    try:
        value = path.stat()
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns
    except FileNotFoundError:
        return None


def raw_inventory(directory, cancel_event):
    raw = directory / 'raw'
    if not raw.exists(): return {}
    if not raw.resolve().is_relative_to(directory): raise ValueError('raw 目录超出会话范围，未读取')
    result = {}
    for path in raw.iterdir():
        checkpoint(cancel_event)
        if len(result) >= 20000: raise ValueError('raw 目录超过本次检查上限 20,000 个文件')
        if path.suffix.lower() in ('.png', '.json'):
            if not path.resolve().is_relative_to(directory): raise ValueError('raw 文件链接超出会话范围，未读取')
            result[path] = signature(path)
    return result


def file_hash(path, cancel_event):
    before = signature(path)
    digest, size = hashlib.sha256(), 0
    with path.open('rb') as stream:
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block: break
            size += len(block)
            if size > 256 * 1024 * 1024: raise ValueError('原图超过 256 MiB 检查上限')
            digest.update(block)
    if signature(path) != before: raise ValueError('文件在读取期间变化，请稍后重新检查')
    return digest.hexdigest()


def audit_session(directory, cancel_event=None, on_progress=None):
    directory = Path(directory).resolve()
    if not directory.is_dir(): raise ValueError('会话目录不存在')
    manifest = directory / 'manifest.jsonl'; before_manifest = signature(manifest)
    inventory = raw_inventory(directory, cancel_event)
    manifest_error, interrupted = None, False
    try:
        if before_manifest and before_manifest[2] > 64 * 1024 * 1024:
            raise ValueError('清单超过 64 MiB 检查上限')
        loaded = read_session(directory, cancel_event=cancel_event)
        records, interrupted = loaded['records'], loaded['interrupted']
    except (OSError, ValueError) as exc:
        records = []; manifest_error = str(exc)
    references, rows = {}, []
    for record in records:
        checkpoint(cancel_event)
        try:
            relative = record.get('image_relative_path')
            path = (directory / (relative or record['image_path'])).resolve()
            if not path.is_relative_to(directory / 'raw') or path.suffix.lower() != '.png':
                raise ValueError('记录未指向本会话 raw 目录内的 PNG，本次未检查')
            if path in references: raise ValueError('多个清单记录指向同一原图')
            references[path] = record
        except (ValueError, TypeError, KeyError) as exc:
            rows.append(dict(path=str(record.get('image_path', '')), status='failed', frame_id=record.get('frame_id'),
                             message=str(exc), request_id=None))
    images = {path for path in inventory if path.suffix.lower() == '.png'} | set(references)
    images |= {path.with_suffix('.png') for path in inventory if path.suffix.lower() == '.json'}
    for index, path in enumerate(sorted(images)):
        checkpoint(cancel_event, on_progress, index, len(images), '核对原图及元数据')
        record = references.get(path)
        row = dict(path=str(path), metadata_path=str(path.with_suffix('.json')),
                   frame_id=record.get('frame_id') if record else None, request_id=None,
                   status='checked' if record else 'unknown' if manifest_error else 'unlisted')
        try:
            with path.with_suffix('.json').open('rb') as stream: payload = stream.read(4 * 1024 * 1024 + 1)
            if len(payload) > 4 * 1024 * 1024: raise ValueError('元数据超过 4 MiB 检查上限')
            metadata = json.loads(payload)
            if not isinstance(metadata, dict): raise ValueError('元数据必须为 JSON 对象')
            row['frame_id'] = metadata.get('frame_id')
            intent = metadata.get('capture_intent')
            row['request_id'] = intent.get('request_id') if isinstance(intent, dict) else None
            digest = file_hash(path, cancel_event); row['actual_sha256'] = digest
            if metadata.get('image_sha256') != digest: raise ValueError('原图 SHA256 与配对元数据不一致')
            if record:
                identity = lambda value: {key: val for key, val in value.items() if key != 'image_path'}
                if identity(metadata) != identity(record): raise ValueError('配对元数据与清单记录不一致')
                row['message'] = '清单、配对元数据及原图内容哈希一致'
            else:
                row['message'] = ('清单无法读取，不能判断是否已记录；' if manifest_error else '未见于完整清单记录；') + \
                    '原图与配对元数据哈希一致，但不证明采集已成功提交'
        except (OSError, ValueError, TypeError) as exc:
            row.update(status='failed', message=str(exc) or type(exc).__name__)
        rows.append(row)
    checkpoint(cancel_event)
    changed = signature(manifest) != before_manifest or raw_inventory(directory, cancel_event) != inventory
    return dict(directory=str(directory), checked_utc=utc_now(), rows=rows, complete_records=len(records),
                manifest_error=manifest_error, interrupted=interrupted, changed=changed,
                scope='manifest and raw PNG/JSON bytes; no image decode, repair, import or precision validation')
