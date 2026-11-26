"""Inspect and relocate direct work references without altering referenced files."""
from copy import deepcopy
from pathlib import Path

from .cloud_io import hash_file
from .task_control import checkpoint
from .work_document import path_slots, validate_document


STATUS_NAMES = dict(verified='哈希一致', present='文件存在 · 未绑定哈希', missing='文件缺失',
                    mismatch='哈希不符', conflict='引用哈希冲突', unreadable='无法读取')


def reference_index(document):
    validate_document(document)
    entries = {}
    names = dict(intrinsics='相机内参', laser='光平面', axis='旋转轴', reconstruction='点云重建')
    fields = dict(manifest_path='采集清单', loaded_manifest_path='已载入清单', intrinsics_path='内参文件',
                  pairing_path='配对文件', laser_calibration_path='光平面报告', geometry_path='几何文件')
    labels = {}
    def label(owner, key, text): labels.setdefault((id(owner), key), set()).add(text)
    for section, name in names.items(): label(document['reports'], section, name + '报告')
    for section in ('laser', 'axis', 'reconstruction'):
        for key in fields:
            if key in document[section]: label(document[section], key, names[section] + ' · ' + fields[key])
    for section in ('intrinsics', 'axis'):
        for record in document[section]['records']:
            label(record, 'image_path', names[section] + ' · 原图')
            if record.get('capture_metadata'):
                label(record['capture_metadata'], 'path', names[section] + ' · 采集元数据')
    for owner, key in path_slots(document):
        if not owner[key]: continue
        path = str(Path(owner[key]).resolve())
        entry = entries.setdefault(path, dict(path=path, uses=0, hashes=set(), labels=set()))
        entry['uses'] += 1
        entry['labels'].update(labels.get((id(owner), key), ()))
        digest_key = {'image_path': 'image_sha256', 'path': 'sha256', 'intrinsics_path': 'intrinsics_sha256',
                      'laser_calibration_path': 'laser_calibration_sha256'}.get(key)
        digest = owner.get(digest_key) if digest_key else None
        if digest: entry['hashes'].add(digest)
    for entry in entries.values(): entry['labels'] = sorted(entry['labels'])
    return list(entries.values())


def folder_replacements(document, old_root, new_root):
    old, new = Path(old_root).resolve(), Path(new_root).resolve()
    if old == new or not new.is_dir():
        raise ValueError('请选择不同且存在的新目录')
    proposals = {}
    for entry in reference_index(document):
        original = Path(entry['path'])
        if original.is_relative_to(old):
            candidate = (new / original.relative_to(old)).resolve()
            if not candidate.is_relative_to(new):
                raise ValueError('候选文件超出新目录')
            proposals[entry['path']] = str(candidate)
    if not proposals: raise ValueError('当前方案没有位于旧目录下的直接引用')
    return proposals


def inspect_references(document, replacements=None, *, cancel_event=None, on_progress=None):
    replacements = replacements or {}
    entries = reference_index(document)
    cache = {}
    for index, entry in enumerate(entries):
        checkpoint(cancel_event, on_progress, index, len(entries), '核对工作方案引用')
        candidate = Path(replacements.get(entry['path'], entry['path'])).resolve()
        entry.update(candidate=str(candidate), changed=str(candidate) != entry['path'], detail='')
        try:
            if len(entry['hashes']) > 1:
                entry.update(status='conflict', detail='同一路径绑定了不同哈希，不能自动替换。')
            elif not candidate.is_file():
                entry.update(status='missing', detail='候选文件不存在或不是普通文件。')
            elif entry['hashes']:
                if str(candidate) not in cache:
                    cache[str(candidate)] = hash_file(candidate, cancel_event)
                actual = cache[str(candidate)]
                matches = actual in entry['hashes']
                entry.update(status='verified' if matches else 'mismatch',
                             detail='SHA256：' + actual)
            else:
                # Direct report/manifest paths in v1/v2 work documents have no content hash.
                with candidate.open('rb') as stream: stream.read(1)
                entry.update(status='present', detail='仅确认文件可读取，未核对内容身份；处理时仍需格式与兼容性校验。')
        except OSError as exc:
            entry.update(status='unreadable', detail=str(exc))
        entry['eligible'] = entry['changed'] and entry['status'] in ('verified', 'present')
        entry['hashes'] = sorted(entry['hashes'])
    checkpoint(cancel_event, on_progress, len(entries), len(entries), '引用核对完成')
    return entries


def relocate_references(document, replacements, *, cancel_event=None, on_progress=None):
    """Revalidate every requested change before changing a detached document copy."""
    entries = inspect_references(document, replacements, cancel_event=cancel_event, on_progress=on_progress)
    paths = {entry['path'] for entry in entries}
    if set(replacements) - paths:
        raise ValueError('待替换引用已不在当前工作方案中')
    if any(entry['changed'] and not entry['eligible'] for entry in entries):
        raise ValueError('候选文件未通过核对，未应用任何路径修改')
    data = deepcopy(document)
    slots = [(owner, key, str(Path(owner[key]).resolve())) for owner, key in path_slots(data) if owner[key]]
    for owner, key, original in slots:
        if original in replacements:
            owner[key] = str(Path(replacements[original]).resolve())
    checkpoint(cancel_event)
    return validate_document(data), entries
