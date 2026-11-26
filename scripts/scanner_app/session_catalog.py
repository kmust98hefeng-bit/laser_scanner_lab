"""Cancelable, read-only session indexing without blocking the acquisition lock."""
from datetime import datetime
import json
from pathlib import Path

from .task_control import checkpoint


def _signature(header, manifest):
    def stat(path):
        try:
            value = path.stat()
        except FileNotFoundError:
            return None
        return value.st_size, value.st_mtime_ns, value.st_ctime_ns
    try:
        return stat(header), stat(manifest)
    except OSError:
        return None


def list_sessions(root, *, cancel_event=None, cache=None):
    root = Path(root)
    checkpoint(cancel_event)
    if not root.exists():
        return []
    cache = cache if cache is not None else {}
    visited = set()
    output = []
    for directory in root.iterdir():
        checkpoint(cancel_event)
        if not directory.is_dir():
            continue
        header_path, manifest = directory / 'session.json', directory / 'manifest.jsonl'
        if not header_path.exists() and not manifest.exists():
            continue
        identity = str(directory.resolve())
        visited.add(identity)
        signature = _signature(header_path, manifest)
        cached = cache.get(identity)
        if signature is not None and cached and cached[0] == signature:
            output.append(dict(cached[1]))
            continue
        item = dict(session_id=directory.name, created_utc='', title='', source='unknown', frames=0,
                    directory=str(directory.resolve()), manifest_interrupted=False, catalog_error='')
        errors = []
        try:
            with header_path.open('rb') as stream:
                content = stream.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError('会话头超过 1 MB')
            header = json.loads(content)
            if not isinstance(header, dict):
                raise ValueError('会话头不是对象')
            if not isinstance(header.get('session_id'), str) or not header['session_id']:
                raise ValueError('缺少会话标识')
            created = header.get('created_utc')
            if not isinstance(created, str) or datetime.fromisoformat(created).utcoffset() is None:
                raise ValueError('创建时间无效或缺少时区')
            if header.get('source') not in ('hardware', 'demo'):
                raise ValueError('数据来源无效')
            item.update({key: header[key] for key in ('session_id', 'created_utc', 'source')})
            item['title'] = header.get('title', '') if isinstance(header.get('title', ''), str) else ''
        except (OSError, ValueError, TypeError) as exc:
            errors.append('会话头无法读取：' + str(exc))
        seen = set()
        try:
            # New, empty sessions do not yet have a manifest.
            if manifest.exists():
                with manifest.open('rb') as stream:
                    # Snapshot the length: continuous acquisition cannot keep the indexer busy forever.
                    remaining = manifest.stat().st_size
                    line_number = 0
                    while remaining > 0:
                        checkpoint(cancel_event)
                        line = stream.readline(min(remaining, 4 * 1024 * 1024 + 1))
                        if not line:
                            raise ValueError('清单在读取期间被截短，请刷新重试')
                        remaining -= len(line); line_number += 1
                        if len(line) > 4 * 1024 * 1024:
                            raise ValueError(f'第 {line_number} 行超过 4 MB')
                        if not line.endswith(b'\n'):
                            item['manifest_interrupted'] = True
                            break
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                            key, digest = row['frame_id'], row['image_sha256']
                            if not isinstance(key, str) or not key or key in seen:
                                raise ValueError('帧标识缺失或重复')
                            if (not isinstance(digest, str) or len(digest) != 64
                                    or any(c not in '0123456789abcdef' for c in digest)):
                                raise ValueError('原图哈希无效')
                            if not isinstance(row.get('image_path'), str) or not row['image_path']:
                                raise ValueError('缺少原图路径')
                        except (ValueError, TypeError, KeyError) as exc:
                            raise ValueError(f'第 {line_number} 行无效：{exc}') from exc
                        seen.add(key); item['frames'] += 1
        except (OSError, ValueError) as exc:
            errors.append('采集清单无法完整读取：' + str(exc))
        item['catalog_error'] = '\n'.join(errors)
        output.append(item)
        if not errors and not item['manifest_interrupted'] and signature == _signature(header_path, manifest):
            cache[identity] = signature, dict(item)
        else:
            cache.pop(identity, None)
    checkpoint(cancel_event)
    for identity in set(cache) - visited:
        del cache[identity]
    return sorted(output, key=lambda row: (row['created_utc'], row['directory']), reverse=True)
