"""Versioned work inputs. A work document never contains device commands."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile


FORMAT = 'luma_work'
MAX_BYTES = 20 * 1024 * 1024


def _text(value):
    if not isinstance(value, str) or len(value) > 32768 or '\0' in value:
        raise ValueError('工作方案含无效文本')


def _number(value, low, high, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high
            or (integer and not isinstance(value, int))):
        raise ValueError('工作方案中的数值超出有效范围')


def _board(board):
    _number(board['columns'], 0, 30, True)
    _number(board['rows'], 0, 30, True)
    _number(board['square_mm'], 0, 1000)


def _binding(section, path_key, digest_key):
    digest = section[digest_key]
    if not isinstance(digest, str) or (digest and (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest))):
        raise ValueError('工作方案中的报告绑定哈希无效')
    if digest and not section[path_key]:
        raise ValueError('报告绑定缺少对应文件')


def _records(records):
    if not isinstance(records, list) or len(records) > 10000:
        raise ValueError('工作方案图像列表无效或过大')
    for record in records:
        _text(record['image_path'])
        if record.get('source') not in (None, 'hardware', 'demo', 'import'):
            raise ValueError('图像来源无效')
        digest = record['image_sha256']
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('工作方案中的图像哈希无效')
        reference = record.get('capture_metadata')
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError('采集元数据引用格式无效')
            _text(reference['path'])
            digest = reference['sha256']
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('采集元数据哈希无效')


def validate_document(document):
    """Validate everything before changing any live widgets."""
    try:
        if not isinstance(document, dict):
            raise ValueError('工作方案结构无效')
        expected = {
                'format', 'version', 'mode', 'page', 'calibration_tab', 'reports',
                'intrinsics', 'laser', 'axis', 'reconstruction'}
        if document.get('version') in (3, 4, 5):
            expected.add('scan_draft')
        if set(document) != expected:
            raise ValueError('工作方案结构不完整或含不支持的字段')
        if document['format'] != FORMAT or type(document['version']) is not int or document['version'] not in (1, 2, 3, 4, 5):
            raise ValueError('不支持此工作方案版本')
        if document['version'] >= 3:
            from .scan_draft import validate_draft
            validate_draft(document['scan_draft'])
        if document['mode'] not in ('hardware', 'demo'):
            raise ValueError('工作方案模式无效')
        _number(document['page'], 0, 6, True)
        _number(document['calibration_tab'], 0, 2, True)
        for field in ('intrinsics', 'laser', 'axis', 'reconstruction'):
            _text(document['reports'][field])
        intrinsic = document['intrinsics']
        _board(intrinsic)
        target = intrinsic.get('target_type', 'checkerboard')
        if (target not in ('checkerboard', 'symmetric_circle_grid')
                or (document['version'] >= 2 and 'target_type' not in intrinsic)
                or (document['version'] == 1 and target != 'checkerboard')):
            raise ValueError('工作方案中的标定板类型无效或版本不匹配')
        _records(intrinsic['records'])
        holdout = intrinsic['holdout_hashes']
        if not isinstance(holdout, list) or not all(isinstance(item, str) for item in holdout):
            raise ValueError('留出图像列表无效')
        if not set(holdout) <= {r['image_sha256'] for r in intrinsic['records']}:
            raise ValueError('留出图像不在当前数据集中')
        for section, fields in (
            ('laser', ('manifest_path', 'intrinsics_path', 'pairing_path')),
            ('reconstruction', ('manifest_path', 'intrinsics_path', 'laser_calibration_path', 'geometry_path')),
        ):
            if section == 'reconstruction' and document['version'] >= 4:
                fields = (*fields, 'laser_calibration_sha256')
                _binding(document[section], 'laser_calibration_path', 'laser_calibration_sha256')
            if section == 'laser' and document['version'] >= 5:
                fields = (*fields, 'intrinsics_sha256')
                _binding(document[section], 'intrinsics_path', 'intrinsics_sha256')
            if set(document[section]) != set(fields):
                raise ValueError('工作方案输入字段无效')
            for field in fields:
                _text(document[section][field])
        axis = document['axis']
        if document['version'] >= 5:
            _binding(axis, 'intrinsics_path', 'intrinsics_sha256')
        _board(axis)
        for field in ('manifest_path', 'loaded_manifest_path', 'intrinsics_path', 'note'):
            _text(axis[field])
        _records(axis['records'])
        if len(axis['rows_data']) != len(axis['records']):
            raise ValueError('轴标定角度与图像数量不一致')
        ids = set()
        for record, row in zip(axis['records'], axis['rows_data']):
            _text(record['frame_id'])
            if not record['frame_id'] or record['frame_id'] in ids:
                raise ValueError('轴标定图像标识为空或重复')
            ids.add(record['frame_id'])
            _text(row['angle_text'])  # unfinished entries are valid drafts
            if row['role'] not in ('train', 'holdout'):
                raise ValueError('轴标定图像用途无效')
        json.dumps(document, allow_nan=False)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('工作方案结构不完整或格式错误') from exc
    return document


def path_slots(document):
    for key in ('intrinsics', 'laser', 'axis', 'reconstruction'):
        yield document['reports'], key
    for section, keys in (
        ('laser', ('manifest_path', 'intrinsics_path', 'pairing_path')),
        ('reconstruction', ('manifest_path', 'intrinsics_path', 'laser_calibration_path', 'geometry_path')),
        ('axis', ('manifest_path', 'intrinsics_path', 'loaded_manifest_path')),
    ):
        for key in keys:
            yield document[section], key
    for section in ('intrinsics', 'axis'):
        for record in document[section]['records']:
            yield record, 'image_path'
            if record.get('capture_metadata') is not None:
                yield record['capture_metadata'], 'path'


def save_document(path, document):
    path = Path(path).resolve()
    data = deepcopy(validate_document(document))
    # The same captured record may be selected in two pages. Snapshot every
    # original path before mutation so shared dictionaries are converted once.
    for owner, key, original in [(owner, key, owner[key]) for owner, key in path_slots(data)]:
        if original:
            target = Path(original).resolve()
            try:
                owner[key] = os.path.relpath(target, path.parent)
            except ValueError:  # another Windows volume
                owner[key] = str(target)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(payload) > MAX_BYTES:
        raise ValueError('工作方案超过 20 MB，无法保存')
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != payload:
            raise ValueError('工作方案写入后核对失败，已有文件保持不变')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_document(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        payload = stream.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError('工作方案超过 20 MB，无法打开')
    try:
        data = validate_document(json.loads(payload))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('工作方案无法解析，请选择有效的 .luma.json 文件') from exc
    for owner, key in path_slots(data):
        if owner[key]:
            owner[key] = str((path.parent / owner[key]).resolve())
    return data
