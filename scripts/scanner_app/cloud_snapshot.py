"""Current loaded cloud view -> annotated PNG with embedded, bounded provenance."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event

import numpy as np
from PyQt5.QtCore import QPointF, QRect, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter
from luma_runtime import APP_VERSION
from .task_control import TaskCancelled, checkpoint

METADATA_KEY = 'LumaSnapshot'
MAX_PIXELS = 32_000_000


def pixel_hash(image):
    rgba = image.convertToFormat(QImage.Format_RGBA8888)
    bits = rgba.constBits(); bits.setsize(rgba.byteCount())
    return hashlib.sha256(bytes(bits)).hexdigest()


def capture_snapshot(view, report, view_name):
    """Run on the GUI thread: freeze pixels and measurement from the same view state."""
    points = view.points
    if points is None or not len(points) or report.get('units') != 'mm' or report.get('source') not in ('demo', 'hardware'):
        raise ValueError('请先载入毫米单位点云')
    selected = list(view.selection)
    if len(selected) > 2 or any(type(i) is not int or not 0 <= i < len(points) for i in selected):
        raise ValueError('测量选择无效，请重新选点')
    count = report['vertex_count']
    if type(count) is not int or count < len(points) or np.any(view.indices < 0) or np.any(view.indices >= count):
        raise ValueError('预览点数或顶点编号与结果不一致')
    dpr = view.devicePixelRatioF()
    if view.width()*view.height()*dpr*dpr > MAX_PIXELS: raise ValueError('视图过大，请缩小窗口后重试')
    measurement = dict(indices=[int(view.indices[i]) for i in selected], points_mm=points[selected].tolist())
    if len(selected) == 2:
        delta = points[selected[1]]-points[selected[0]]
        measurement.update(delta_mm=delta.tolist(), distance_mm=float(np.linalg.norm(delta)))
    hashes = dict(report_sha256=report.get('viewer_report_sha256'),
                  ply_sha256=report.get('viewer_ply_sha256', report.get('ply_sha256')))
    for value in hashes.values():
        if value is not None and (not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError('显示结果的哈希记录无效，请重新载入')
    meta = dict(schema_version=1, kind='luma_cloud_view_snapshot', version=APP_VERSION,
        created_utc=datetime.now(timezone.utc).isoformat(), units='mm', source=report['source'],
        coordinate_frame=report.get('coordinate_frame'), report_path=str(report['result_path']),
        **hashes, integrity=report.get('viewer_integrity', 'unknown'),
        source_integrity=report.get('viewer_source_integrity', report.get('viewer_integrity', 'unknown')),
        preview_points=len(points), full_vertex_count=count, measurement=measurement,
        view=dict(name=str(view_name), projection='orthographic', rotation=view.rotation.tolist(),
                  center_mm=view.center.tolist(), radius_mm=view.radius, zoom=view.zoom,
                  pan_logical_px=view.pan.tolist(), viewport_logical_px=[view.width(), view.height()], device_pixel_ratio=dpr),
        evidence_scope='current_loaded_view_only', source_files_rechecked=False, raw_images_included=False)
    json.dumps(meta, allow_nan=False)  # Fail before rendering if the current view is invalid.
    canvas = view.grab().toImage()
    if canvas.isNull(): raise OSError('无法读取当前点云视图')
    width = view.width(); margin = 16
    font = QFont(view.font()); font.setPointSizeF(10)
    metrics = QFontMetrics(font)
    source = '演示数据' if report['source'] == 'demo' else '实机采集记录'
    header = f'Luma · 点云视图 · {source}\n预览 {len(points):,} / {count:,} 点 · {view_name} · 正交投影 · 单位 mm'
    xyz = lambda values: ', '.join(f'{value:.6g}' for value in values)
    if len(selected) == 2:
        footer = (f"两点三维距离 {measurement['distance_mm']:.6g} mm · ΔXYZ ({xyz(measurement['delta_mm'])}) mm\n"
                  f"A ({xyz(measurement['points_mm'][0])}) · B ({xyz(measurement['points_mm'][1])}) mm\n"
                  'A/B 为抽样顶点，测距不代替独立尺寸验收。')
    elif selected: footer = f"仅选择 A 点 ({xyz(measurement['points_mm'][0])}) mm，尚无两点距离。"
    else: footer = '未选择两点测量。'
    if meta['source_integrity'] == 'legacy_without_hash': footer += '\n旧来源未记录原始点云哈希，无法证明文件在载入或打包前未改动。'
    footer += '\n报告 SHA256 ' + (hashes['report_sha256'][:16]+'…' if hashes['report_sha256'] else '未记录')
    footer += ' · 点云 SHA256 ' + (hashes['ply_sha256'][:16]+'…' if hashes['ply_sha256'] else '未记录')
    footer += '\n按当前已载入数据生成，本次未重读磁盘文件。完整来源与视图参数嵌入 PNG。'
    flags = Qt.TextWordWrap | Qt.AlignLeft | Qt.AlignTop
    height = lambda text: metrics.boundingRect(QRect(0,0,max(1,width-2*margin),10000), flags, text).height()+2*margin
    header_height, footer_height = height(header), height(footer)
    total = header_height+view.height()+footer_height
    if width*total*dpr*dpr > MAX_PIXELS: raise ValueError('导出图片超过 3200 万像素，请缩小窗口')
    image = QImage(round(width*dpr), round(total*dpr), QImage.Format_ARGB32)
    if image.isNull(): raise OSError('无法分配视图图片')
    image.setDevicePixelRatio(dpr); image.fill(QColor('#101722'))
    painter = QPainter(image)
    try:
        painter.setFont(font); painter.setPen(QColor('#e1e9f4'))
        painter.drawText(QRect(margin,margin,width-2*margin,header_height-2*margin),flags,header)
        painter.drawImage(QPointF(0,header_height),canvas)
        painter.drawText(QRect(margin,header_height+view.height()+margin,width-2*margin,footer_height-2*margin),flags,footer)
    finally: painter.end()
    meta.update(image_pixels=[image.width(),image.height()], viewport_image_rect=[0,round(header_height*dpr),canvas.width(),canvas.height()],
                rgba_sha256=pixel_hash(image), caption=dict(header=header,footer=footer))
    encoded = json.dumps(meta,ensure_ascii=False,sort_keys=True,allow_nan=False)
    if len(encoded.encode('utf-8')) > 64*1024: raise ValueError('视图元数据过长')
    image.setText(METADATA_KEY,encoded)
    return image,meta


def file_identity(path):
    try:
        state=path.stat();return (state.st_dev,state.st_ino,state.st_size,state.st_mtime_ns)
    except FileNotFoundError:return None


def save_snapshot(image, destination, *, overwrite=False, cancel_event=None, on_progress=None):
    destination=Path(destination).resolve()
    if destination.suffix.lower() != '.png':raise ValueError('请使用 .png 文件名')
    previous=file_identity(destination)
    if previous is not None and not overwrite:raise FileExistsError('文件已存在，请选择其他名称')
    if destination.is_dir():raise ValueError('保存路径是目录')
    metadata=image.text(METADATA_KEY)
    expected=json.loads(metadata)
    if image.width()*image.height()>MAX_PIXELS or pixel_hash(image)!=expected['rgba_sha256']:
        raise ValueError('待保存图片与捕获快照不一致')
    temporary=None
    try:
        checkpoint(cancel_event,on_progress,0,3,'编码当前点云视图')
        fd,name=tempfile.mkstemp(prefix='.luma_view_',suffix='.png',dir=destination.parent);os.close(fd);temporary=Path(name)
        if not image.save(str(temporary),'PNG'):raise OSError('PNG 写入失败')
        with temporary.open('rb+') as stream:os.fsync(stream.fileno())
        checkpoint(cancel_event,on_progress,1,3,'回读视图图片与来源信息')
        loaded=QImage(str(temporary))
        if (loaded.isNull() or loaded.size()!=image.size() or loaded.text(METADATA_KEY)!=metadata
                or pixel_hash(loaded)!=expected['rgba_sha256']):raise OSError('PNG 回读核对失败')
        checkpoint(cancel_event,on_progress,2,3,'保存已核对的视图图片')
        if file_identity(destination)!=previous:raise OSError('保存期间目标文件发生变化，请重新选择')
        if overwrite and previous is not None:os.replace(temporary,destination)
        elif os.name=='nt':os.rename(temporary,destination)
        else:os.link(temporary,destination)
        return dict(path=str(destination),width=image.width(),height=image.height(),source=expected['source'])
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


class SnapshotWorker(QThread):
    progress=pyqtSignal(int,int,str)
    completed=pyqtSignal(dict)
    cancelled=pyqtSignal()
    failed=pyqtSignal(str)

    def __init__(self,image,destination,overwrite,parent):
        super().__init__(parent);self.image=image.copy();self.destination=destination;self.overwrite=overwrite;self.cancel_event=Event()

    def run(self):
        try:result=save_snapshot(self.image,self.destination,overwrite=self.overwrite,cancel_event=self.cancel_event,on_progress=self.progress.emit)
        except TaskCancelled:self.cancelled.emit()
        except Exception as exc:self.failed.emit(str(exc) or type(exc).__name__)
        else:self.completed.emit(result)
