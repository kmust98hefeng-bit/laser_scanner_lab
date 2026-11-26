"""Portable result delivery with verified content and atomic archive publication."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .cloud_io import hash_file, load_result, read_result_cloud, read_result_report
from .task_control import checkpoint


def encode(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def destination_identity(path):
    try:
        state = path.lstat()
    except FileNotFoundError:
        return None
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns


def checked_measurement(measurement, preview):
    if measurement is None:
        return None
    try:
        indices = measurement['indices']
        if (not isinstance(indices, list) or len(indices) != 2 or indices[0] == indices[1]
                or any(type(index) is not int for index in indices)):
            raise ValueError('测量顶点编号无效')
        lookup = {int(index): point for index, point in zip(preview['indices'], preview['points'])}
        points = np.asarray([lookup[index] for index in indices])
        supplied = np.asarray(measurement['points_mm'], dtype=float)
        if supplied.shape != (2, 3) or not np.array_equal(points, supplied):
            raise ValueError('测量坐标与当前点云不符')
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('测量不属于当前点云的预览顶点') from exc
    delta = points[1] - points[0]
    # Recalculate derived values from verified vertices rather than copying display text.
    return dict(schema_version=1, units='mm', kind='sampled_cloud_vertex_distance',
                reconstruction_report='report.json', ply_sha256=preview['sha256'],
                indices=indices, points_mm=points.tolist(), delta_mm=delta.tolist(),
                distance_mm=float(np.linalg.norm(delta)),
                note='预览顶点间三维距离，不是独立实物尺寸精度验收。')


def export_coordinates(report_path, destination, *, expected_report_sha256, expected_ply_sha256,
                       overwrite=False, cancel_event=None, on_progress=None):
    """Stream all verified vertices to text without rounding their source tokens."""
    destination = Path(destination).absolute()
    extension = destination.suffix.lower()
    if extension not in ('.xyz', '.csv'):
        raise ValueError('坐标文件须使用 .xyz 或 .csv 扩展名')
    if not expected_report_sha256 or not expected_ply_sha256:
        raise ValueError('请先重新载入点云，取得当前报告与点云的校验信息')
    previous = destination_identity(destination)
    if previous is not None and not overwrite:
        raise FileExistsError('坐标文件已存在，请选择其他文件名')
    report = read_result_report(report_path, cancel_event=cancel_event, on_progress=on_progress)
    if report['viewer_report_sha256'] != expected_report_sha256:
        raise ValueError('重建报告已改变，请重新载入后导出')
    source = Path(report['result_path'])
    paths = {source}
    inputs = report.get('inputs')
    for reference in inputs.values() if isinstance(inputs, dict) else ():
        if isinstance(reference, dict) and isinstance(reference.get('path'), str) and reference['path']:
            paths.add((source.parent / reference['path']).resolve())
    if destination.resolve() in paths:
        raise ValueError('坐标文件不能覆盖重建输入或报告')
    descriptor, name = tempfile.mkstemp(prefix='.luma_export_', suffix='.tmp', dir=destination.parent)
    temporary = Path(name)
    try:
        digest = hashlib.sha256()
        separator = b',' if extension == '.csv' else b' '
        with os.fdopen(descriptor, 'wb') as stream:
            def write(data):
                if stream.write(data) != len(data):
                    raise OSError('坐标文件写入不完整')
                digest.update(data)

            if extension == '.csv':
                write(b'x_mm,y_mm,z_mm\n')
            report, cloud = read_result_cloud(report, cancel_event=cancel_event, on_progress=on_progress,
                                              on_vertex=lambda fields: write(separator.join(fields) + b'\n'))
            if cloud is None or cloud['sha256'] != expected_ply_sha256:
                raise ValueError('点云与当前显示结果不符，请重新载入后导出')
            if destination.resolve() == Path(report['ply_path']).resolve():
                raise ValueError('坐标文件不能覆盖原始点云')
            stream.flush()
            os.fsync(stream.fileno())
        checkpoint(cancel_event, on_progress, message='回读核对坐标文件')
        if hash_file(temporary, cancel_event) != digest.hexdigest():
            raise OSError('坐标文件回读校验失败')
        if hash_file(source, cancel_event) != expected_report_sha256:
            raise ValueError('重建报告在导出期间改变')
        checkpoint(cancel_event, on_progress, 1, 1, '坐标文件校验完成，正在保存')
        if destination_identity(destination) != previous:
            raise FileExistsError('导出期间目标文件已变化，请重新选择')
        if overwrite and previous is not None:
            os.replace(temporary, destination)
        elif os.name == 'nt':
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
        return dict(path=str(destination), vertex_count=report['vertex_count'], units='mm', format=extension[1:],
                    sha256=digest.hexdigest(), source=report['source'])
    finally:
        temporary.unlink(missing_ok=True)


def export_result(report_path, destination, *, expected_report_sha256, expected_ply_sha256,
                  measurement=None, overwrite=False, cancel_event=None, on_progress=None):
    """Export full cloud, local viewing report and unchanged source report; never raw captures.

    The destination is only published after all input and archived cloud hashes pass.
    The caller must explicitly authorize replacement of an existing destination.
    """
    source = Path(report_path).resolve()
    destination = Path(destination).absolute()
    if destination.suffix.lower() != '.zip':
        raise ValueError('结果包文件名须以 .zip 结尾')
    if not expected_report_sha256 or not expected_ply_sha256:
        raise ValueError('请先重新载入点云，取得当前报告与点云的校验信息')
    if destination.exists() and not overwrite:
        raise FileExistsError('结果包已存在，请使用新文件名')
    report, preview = load_result(source, cancel_event=cancel_event, on_progress=on_progress)
    if report['viewer_report_sha256'] != expected_report_sha256:
        raise ValueError('重建报告已改变，请重新载入后导出')
    if preview is None or preview['sha256'] != expected_ply_sha256:
        raise ValueError('点云与当前显示结果不符，请重新载入后导出')
    cloud = Path(report['ply_path'])
    if destination.resolve() in (source, cloud.resolve()):
        raise ValueError('结果包不能覆盖输入文件')
    with source.open('rb') as stream:
        original = stream.read(20 * 1024 * 1024 + 1)
    if hashlib.sha256(original).hexdigest() != expected_report_sha256:
        raise ValueError('重建报告在导出期间改变')
    distance = checked_measurement(measurement, preview)
    portable = {key: value for key, value in report.items() if not key.startswith('viewer_')}
    portable.update(result_path='report.json', ply_path='cloud.ply', ply_relative_path='cloud.ply',
                    ply_sha256=preview['sha256'],
                    delivery=dict(schema_version=1, source_report='source_report.json',
                                  source_report_sha256=expected_report_sha256,
                                  source_integrity=report['viewer_source_integrity'], raw_inputs_included=False))
    readme = ('Luma 点云结果包\n\n在 Luma 的“点云重建”页点击“载入结果包”，选择此 ZIP，核对后自动保存并载入。\n'
              '旧版也可解压到同一目录后点击“载入已有结果”，选择 report.json。\n'
              'cloud.ply 是完整点云，单位 mm，坐标系为原报告定义的固定参考系。\n'
              'source_report.json 是未修改的原始重建报告；report.json 仅调整点云引用并增加交付说明。\n'
              'manifest.json 记录包内各文件的 SHA256 和字节数。\n'
              '本包不含原始采集图、内参和几何输入，不能单凭本包重新标定或重建。原报告中的输入路径仅供来源追溯。\n'
              '如有 measurement.json，它记录导出时选中的两个预览顶点及其三维距离。\n'
              '数据来源：' + ('演示合成数据，不是实物扫描。' if report['source'] == 'demo' else '硬件采集重建。') + '\n'
              '重建状态：' + str(report['status']) + '；结果包不构成独立尺寸精度验收。\n' +
              ('旧报告未记录点云哈希；本次哈希仅固定导出时内容，不能证明之前未被修改。\n'
               if report['viewer_source_integrity'] == 'legacy_without_hash' else ''))
    contents = {'report.json': encode(portable), 'source_report.json': original,
                'README.txt': readme.encode('utf-8')}
    if distance is not None:
        contents['measurement.json'] = encode(distance)
    inventory = {}
    descriptor, temporary_name = tempfile.mkstemp(prefix='.luma_export_', suffix='.tmp', dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for name, data in contents.items():
                checkpoint(cancel_event)
                archive.writestr(name, data)
                inventory[name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            digest, size = hashlib.sha256(), 0
            total = cloud.stat().st_size
            with cloud.open('rb') as reader, archive.open('cloud.ply', 'w', force_zip64=True) as writer:
                while True:
                    checkpoint(cancel_event, on_progress, size * 1000 // max(total, 1), 1000, '打包完整点云')
                    block = reader.read(min(1024 * 1024, total - size))
                    if not block:
                        break
                    writer.write(block); digest.update(block); size += len(block)
                if reader.read(1):
                    raise ValueError('点云在导出期间改变，结果包未提交')
            if digest.hexdigest() != expected_ply_sha256:
                raise ValueError('点云在导出期间改变，结果包未提交')
            inventory['cloud.ply'] = dict(sha256=digest.hexdigest(), bytes=size)
            manifest = dict(schema_version=1, kind='luma_reconstruction_delivery',
                            created_utc=datetime.now(timezone.utc).isoformat(), source=report['source'],
                            units='mm', raw_inputs_included=False, files=inventory)
            archive.writestr('manifest.json', encode(manifest))
        with zipfile.ZipFile(temporary) as archive:
            for name, expected in inventory.items():
                digest, size = hashlib.sha256(), 0
                with archive.open(name) as reader:
                    while True:
                        checkpoint(cancel_event, on_progress, size * 1000 // max(expected['bytes'], 1), 1000,
                                   '核对结果包：' + name)
                        block = reader.read(1024 * 1024)
                        if not block: break
                        digest.update(block); size += len(block)
                if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
                    raise ValueError('结果包回读校验失败：' + name)
            if archive.read('manifest.json') != encode(manifest):
                raise ValueError('结果包清单回读校验失败')
        with temporary.open('rb+') as stream:
            os.fsync(stream.fileno())
        checkpoint(cancel_event, on_progress, 1, 1, '结果包校验完成，正在保存')
        if overwrite:
            os.replace(temporary, destination)
        elif os.name == 'nt':
            # Windows rename refuses an existing target and also works on removable drives.
            os.rename(temporary, destination)
        else:
            # Atomic no-clobber publication, also protects a destination created during export.
            os.link(temporary, destination)
        return dict(path=str(destination), files=len(inventory) + 1, measurement_included=distance is not None)
    finally:
        temporary.unlink(missing_ok=True)
