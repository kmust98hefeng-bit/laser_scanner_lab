"""Bounded, identity-bound interchange of independently measured table angles."""
import csv
import io
import math
import os
from pathlib import Path
import tempfile

MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 10000
FIELDS = ['frame_id', 'image_sha256', 'measured_output_deg']


def parse_angles(payload, records, *, allow_blank=False):
    if len(payload) > MAX_BYTES or len(records) > MAX_ROWS:
        raise ValueError('角度表超过当前上限（2 MiB／10,000 帧）')
    try:
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig'), newline=''), strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(FIELDS).issubset(fields):
            raise ValueError('表头须包含 frame_id、image_sha256、measured_output_deg，且不能重复')
        values = {}
        for row in reader:
            line = reader.line_num
            key = row['frame_id']
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'第 {line} 行列数与表头不符')
            if key not in records or key in values:
                raise ValueError(f'第 {line} 行帧标识重复或不属于当前清单：{key}')
            if row['image_sha256'] != records[key]['image_sha256']:
                raise ValueError(f'第 {line} 行原图 SHA256 不匹配：{key}')
            angle = row['measured_output_deg'].strip()
            try:
                valid = (not angle and allow_blank) or math.isfinite(float(angle))
            except (ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(f'第 {line} 行角度须为有限数值（单位 °）：{key}')
            entry = dict(angle_text=angle)
            if 'role' in fields:
                if row['role'] not in ('train', 'holdout'):
                    raise ValueError(f'第 {line} 行用途须为 train 或 holdout')
                entry['role'] = row['role']
            values[key] = entry
            if len(values) > MAX_ROWS:
                raise ValueError('角度表超过 10,000 帧')
        missing = set(records) - set(values)
        if missing:
            raise ValueError(f'角度表缺少 {len(missing)} 帧，例如：{next(iter(sorted(missing)))}')
        if not values:
            raise ValueError('请先载入非空的图像清单')
        return values
    except (UnicodeError, csv.Error) as exc:
        raise ValueError('无法读取 UTF-8 CSV 角度表：' + str(exc)) from exc


def read_angles(path, records):
    with Path(path).open('rb') as stream:
        return parse_angles(stream.read(MAX_BYTES + 1), records)


def write_angles(path, records, rows, *, include_roles=False, overwrite=False):
    """Export complete or blank templates, verifying before atomic publication."""
    target = Path(path).absolute()
    if target.suffix.lower() != '.csv':
        raise ValueError('角度表文件名须以 .csv 结尾')
    if set(rows) != set(records):
        raise ValueError('待导出的角度行与图像清单不符')
    if len(records) > MAX_ROWS:
        raise ValueError('角度表超过 10,000 帧')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(FIELDS + (['role'] if include_roles else []))
    for key, record in records.items():
        writer.writerow([key, record['image_sha256'], rows[key]['angle_text']]
                        + ([rows[key]['role']] if include_roles else []))
    payload = stream.getvalue().encode('utf-8-sig')
    parse_angles(payload, records, allow_blank=True)
    if target.exists() and not overwrite:
        raise FileExistsError('角度表已存在，请使用新文件名')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.angles_', suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            output.write(payload); output.flush(); os.fsync(output.fileno())
        if temporary.read_bytes() != payload:
            raise ValueError('角度表写入后核对失败')
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
