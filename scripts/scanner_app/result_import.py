"""Verify Luma delivery archives before publishing an independent local result."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import zipfile

import numpy as np

from .cloud_io import load_result, read_result_report
from .core import run_id, utc_now
from .result_export import checked_measurement, encode
from .storage_capacity import capacity_snapshot, format_bytes
from .task_control import checkpoint


MIB = 1024 * 1024
LIMITS = {'manifest.json': 64 * 1024, 'report.json': 20 * MIB, 'source_report.json': 20 * MIB,
          'README.txt': MIB, 'measurement.json': MIB, 'cloud.ply': 16 * 1024 * MIB}
REQUIRED = {'manifest.json', 'report.json', 'source_report.json', 'README.txt', 'cloud.ply'}


def signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('JSON 字段重复：' + key)
            result[key] = value
        return result
    def constant(value): raise ValueError('JSON 含非有限数值：' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def check_members(archive):
    members = archive.infolist()
    names = [item.filename for item in members]
    if len(names) != len(set(names)) or not REQUIRED <= set(names) or not set(names) <= set(LIMITS):
        raise ValueError('结果包成员缺失、重复或包含不支持的文件；请选择 Luma 导出的 ZIP')
    for member in members:
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (member.is_dir() or mode not in (0, stat.S_IFREG) or member.flag_bits & 1
                or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or not 0 <= member.file_size <= LIMITS[member.filename]):
            raise ValueError('结果包成员类型、压缩方式或大小不支持：' + member.filename)
    manifest = strict_json(archive.read('manifest.json'))
    if (not isinstance(manifest, dict) or type(manifest.get('schema_version')) is not int
            or manifest['schema_version'] != 1 or manifest.get('kind') != 'luma_reconstruction_delivery'
            or manifest.get('units') != 'mm' or manifest.get('source') not in ('demo', 'hardware')
            or manifest.get('raw_inputs_included') is not False
            or not isinstance(manifest.get('files'), dict)
            or set(manifest['files']) != set(names) - {'manifest.json'}):
        raise ValueError('结果包清单格式或成员列表不匹配')
    for member in members:
        if member.filename == 'manifest.json': continue
        value = manifest['files'][member.filename]
        if (not isinstance(value, dict) or type(value.get('bytes')) is not int
                or value['bytes'] != member.file_size or not valid_digest(value.get('sha256'))):
            raise ValueError('结果包清单的大小或 SHA256 无效：' + member.filename)
    return members, manifest


def check_reports(directory, manifest, cancel_event, on_progress):
    # Inspect portable references before load_result can resolve any paths.
    portable = strict_json((directory / 'report.json').read_bytes())
    original = strict_json((directory / 'source_report.json').read_bytes())
    if not isinstance(portable, dict) or not isinstance(original, dict):
        raise ValueError('结果包报告格式无效')
    cloud_hash = manifest['files']['cloud.ply']['sha256']
    delivery = portable.get('delivery')
    original_delivery = original.get('delivery')
    legacy = (not original.get('ply_sha256') or isinstance(original_delivery, dict)
              and original_delivery.get('source_integrity') == 'legacy_without_hash')
    if (portable.get('ply_path') != 'cloud.ply' or portable.get('ply_relative_path') != 'cloud.ply'
            or portable.get('ply_sha256') != cloud_hash or portable.get('source') != manifest['source']
            or not isinstance(delivery, dict) or delivery.get('schema_version') != 1
            or delivery.get('source_report') != 'source_report.json'
            or delivery.get('source_report_sha256') != manifest['files']['source_report.json']['sha256']
            or delivery.get('raw_inputs_included') is not False
            or delivery.get('source_integrity') != ('legacy_without_hash' if legacy else 'verified')
            or original.get('ply_sha256') is not None and original['ply_sha256'] != cloud_hash):
        raise ValueError('结果包报告引用、点云哈希或原始来源不一致')
    def geometry(value):
        return {k: v for k, v in value.items() if not k.startswith('viewer_') and k not in
                ('result_path', 'ply_path', 'ply_relative_path', 'ply_sha256', 'delivery')}
    if geometry(portable) != geometry(original):
        raise ValueError('结果包报告与原始报告的重建内容不同')
    read_result_report(directory / 'source_report.json', cancel_event=cancel_event)
    report, preview = load_result(directory / 'report.json', cancel_event=cancel_event, on_progress=on_progress)
    if preview is None or not report['vertex_count']:
        raise ValueError('结果包没有可查看的点云')
    measurement = None
    if 'measurement.json' in manifest['files']:
        supplied = strict_json((directory / 'measurement.json').read_bytes())
        if (not isinstance(supplied, dict) or supplied.get('schema_version') != 1
                or supplied.get('units') != 'mm' or supplied.get('kind') != 'sampled_cloud_vertex_distance'
                or supplied.get('reconstruction_report') != 'report.json' or supplied.get('ply_sha256') != cloud_hash):
            raise ValueError('结果包测量来源无效')
        measurement = checked_measurement(supplied, preview)
        if (supplied.get('distance_mm') != measurement['distance_mm']
                or not np.array_equal(supplied.get('delta_mm'), measurement['delta_mm'])):
            raise ValueError('结果包测量值与点云顶点不符')
    return report, preview, measurement


def import_result(package_path, output_root, *, cancel_event=None, on_progress=None):
    try:
        return _import_result(package_path, output_root, cancel_event=cancel_event, on_progress=on_progress)
    except zipfile.BadZipFile as exc:
        raise ValueError('结果包 ZIP 损坏或文件校验失败，请重新取得完整的 Luma 结果包') from exc
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise ValueError('结果包 JSON 内容损坏或结构不支持') from exc


def _import_result(package_path, output_root, *, cancel_event=None, on_progress=None):
    package = Path(package_path).resolve()
    output = Path(output_root).resolve()
    checkpoint(cancel_event)
    with package.open('rb') as source:
        before = signature(os.fstat(source.fileno()))
        if before[2] > sum(LIMITS.values()) + MIB:
            raise ValueError('结果包超过支持的大小上限')
        digest, read = hashlib.sha256(), 0
        while True:
            checkpoint(cancel_event, on_progress, read * 1000 // max(before[2], 1), 1000, '核对结果包文件')
            block = source.read(MIB)
            if not block: break
            read += len(block)
            if read > before[2]: raise ValueError('结果包在读取期间变化')
            digest.update(block)
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            members, manifest = check_members(archive)
            budget = sum(item.file_size for item in members) + 16 * MIB
            capacity = capacity_snapshot(output, budget)
            if not capacity['enough']:
                raise OSError(f'导入空间不足：可用 {format_bytes(capacity["free_bytes"])}，需要预算 {format_bytes(budget)}')
            output.mkdir(parents=True, exist_ok=True)
            destination = output / ('package_' + run_id())
            with tempfile.TemporaryDirectory(prefix='.luma_import_', dir=output) as temporary:
                directory = Path(temporary).resolve()
                assert directory.parent == output
                for member in members:
                    checkpoint(cancel_event)
                    size, content_hash = 0, hashlib.sha256()
                    # Only exact allowlisted flat names are written, never extractall.
                    with archive.open(member) as reader, (directory / member.filename).open('xb') as writer:
                        while True:
                            checkpoint(cancel_event, on_progress, size * 1000 // max(member.file_size, 1), 1000,
                                       '解包并核对：' + member.filename)
                            block = reader.read(MIB)
                            if not block: break
                            size += len(block)
                            if size > member.file_size: raise ValueError('解包文件超出声明大小')
                            writer.write(block); content_hash.update(block)
                        writer.flush(); os.fsync(writer.fileno())
                    if size != member.file_size or (member.filename != 'manifest.json'
                            and content_hash.hexdigest() != manifest['files'][member.filename]['sha256']):
                        raise ValueError('结果包文件 SHA256 或大小不符：' + member.filename)
                report, preview, measurement = check_reports(directory, manifest, cancel_event, on_progress)
                if before != signature(os.fstat(source.fileno())) or before != signature(package.stat()):
                    raise ValueError('结果包在读取期间变化，请重新导入')
                receipt = dict(schema_version=1, imported_utc=utc_now(), package_path=str(package),
                    package_sha256=digest.hexdigest(), raw_inputs_included=False,
                    note='包内完整性核对，不认证文件作者、硬件精度或采集真实性。')
                with (directory / 'import_receipt.json').open('xb') as writer:
                    writer.write(encode(receipt)); writer.flush(); os.fsync(writer.fileno())
                checkpoint(cancel_event, on_progress, 1, 1, '结果包核对完成，正在保存')
                if before != signature(os.fstat(source.fileno())) or before != signature(package.stat()):
                    raise ValueError('结果包在读取期间变化，请重新导入')
                if destination.exists(): raise FileExistsError('导入目标已存在，请重试生成新目录')
                os.rename(directory, destination)
                # Publication is the commit point. A late cancel cannot undo the saved result.
                report.update(result_path=str(destination / 'report.json'), ply_path=str(destination / 'cloud.ply'),
                              viewer_reopened=True, viewer_import_directory=str(destination))
                return report, preview, measurement
