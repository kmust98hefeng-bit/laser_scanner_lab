"""Read verified raw session images and format explicitly historical metadata."""
from pathlib import Path

from .core import SessionStore, image_statistics
from .reconstruction import _read_frame
from .task_control import checkpoint
from .laser_capture import laser_label


def import_session_selection(directory, selected, *, cancel_event=None, on_progress=None):
    """Revalidate the selected snapshot and sidecars before a dataset transaction."""
    import cv2
    from .image_import import read_image_record, _metadata, import_failure_reason
    checkpoint(cancel_event, on_progress, message='重新核对所选会话记录')
    current = {record['frame_id']: record for record in read_session(directory, cancel_event=cancel_event)['records']}
    records, rejected, seen, items = [], [], set(), []
    duplicates = 0
    for index, original in enumerate(selected):
        checkpoint(cancel_event, on_progress, index, len(selected), '核对所选原图与采集身份')
        try:
            item = current.get(original['frame_id'])
            identity = lambda value: {k: v for k, v in value.items() if k != 'image_path'}
            if item is None or identity(item) != identity(original):
                raise ValueError('选中后会话记录已变化或移除，请重新浏览选择')
            record = read_image_record(item['image_path'])
            if 'capture_metadata' not in record:
                raise ValueError('缺少原图对应的采集元数据 JSON，请恢复后重试')
            if any(record.get(key) != item.get(key) for key in
                   ('image_sha256', 'source', 'serial', 'width', 'height', 'pixel_format')):
                raise ValueError('原图或采集身份与所选会话记录不一致')
            metadata, digest = _metadata(Path(record['capture_metadata']['path']))
            if (digest != record['capture_metadata']['sha256'] or metadata.get('frame_id') != item['frame_id']
                    or metadata.get('session_id') != item.get('session_id')):
                raise ValueError('采集元数据帧标识不符或读取期间变化')
            if identity(metadata) != identity(item):
                raise ValueError('采集元数据与清单记录不一致，请核对会话文件')
            record.update({key: item[key] for key in ('frame_id', 'session_id', 'saved_utc') if key in item})
            detail = dict(path=record['image_path'], image_sha256=record['image_sha256'],
                          size=f'{record["width"]} × {record["height"]}', serial=record.get('serial'))
            if record['image_sha256'] in seen:
                duplicates += 1
                items.append(dict(detail, status='duplicate', reason='本批次图像内容重复'))
            else:
                seen.add(record['image_sha256']); records.append(record)
                items.append(dict(detail, status='added', reason='会话、原图与采集身份已核对'))
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            reason = import_failure_reason(exc)
            rejected.append(dict(path=str(original.get('image_path', '未知原图')), reason=reason))
            items.append(dict(path=str(original.get('image_path', '未知原图')), status='rejected', reason=reason))
    checkpoint(cancel_event, on_progress, len(selected), len(selected), '所选原图核对完成')
    return dict(records=records, rejected=rejected, duplicates=duplicates, items=items)


def read_session(directory, *, cancel_event=None):
    # This independent reader never takes the acquisition owner's SessionStore lock.
    directory = Path(directory).resolve()
    records, interrupted = SessionStore(directory.parent).records(directory, cancel_event=cancel_event)
    return dict(records=records, interrupted=interrupted)


def read_session_image(directory, record, *, cancel_event=None):
    checkpoint(cancel_event)
    gray = _read_frame(record, Path(directory).resolve(),
                       [record.get('width'), record.get('height')], record.get('serial'), require_full=False)
    checkpoint(cancel_event)
    statistics = image_statistics(gray)
    checkpoint(cancel_event)
    return dict(gray=gray, statistics=statistics)


def record_description(record):
    value = record.get('source')
    source = {'demo': '演示', 'hardware': '硬件'}.get(value, '未知') if isinstance(value, str) else '未知'
    lines = [f'来源：{source} · 相机：{record.get("serial") or "未记录"}',
             f'帧标识：{record["frame_id"]}', f'保存时间：{record.get("saved_utc") or "未记录"}',
             f'原图：{record.get("width", "未知")} × {record.get("height", "未知")} · {record.get("pixel_format") or "未记录"}']
    settings = record.get('settings_readback')
    if record.get('laser_capture') is not None:
        lines.append('拍摄时激光标注（操作者填写）：' + laser_label(record))
    settings = settings if isinstance(settings, dict) else {}
    lines.append(f'保存时相机读回：曝光 {settings.get("ExposureTime", "未记录")} µs · 增益 {settings.get("Gain", "未记录")} dB')
    window = record.get('acquisition_window')
    if isinstance(window, dict):
        offset, size = window.get('offset_px'), window.get('size_px')
        if (isinstance(offset, list) and isinstance(size, list) and len(offset) == len(size) == 2
                and all(type(value) is int for value in offset + size)):
            lines.append(f'相机窗口：起点 ({offset[0]}, {offset[1]}) px · {size[0]} × {size[1]} px')
    stage = record.get('stage_state')
    stage = stage if isinstance(stage, dict) else {}
    lines.append('保存时转台快照（历史记录，不是实时状态）：')
    lines.append(f'电机速度 {stage.get("speed_rpm", "未记录")} rpm · 报警 {stage.get("alarm", "未记录")} · '
                 f'使能 {stage.get("software_enable", "未记录")}')
    if record.get('association') == 'verified_station_capture':
        context = record.get('scan_context')
        context = context if isinstance(context, dict) else {}
        label = '扫描任务记录的演示合成角度' if source == '演示' else '扫描任务记录的台面测量角度'
        lines.append(f'{label}：{context.get("measured_output_deg", "未记录")}°')
        lines.append('此处展示清单记录；浏览原图不重新验收扫描同步或定位精度。')
    else:
        lines.append('手动采集快照未与曝光同步，不据此判断台面角度或定位到位。')
    lines.append('原图 SHA256：' + record['image_sha256'])
    return '\n'.join(lines)
