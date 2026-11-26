"""Hash-bound inspection of source frames and the report's stripe settings."""
from bisect import bisect_right
from pathlib import Path
import re

from .reconstruction import (_frame_stripe_profile, _load_manifest, _project_frame, _read_frame,
                             _stripe_profile, extract_stripe, prepare_reconstruction)
from .laser_capture import read_declared_laser
from .task_control import checkpoint


REASONS = {'low_contrast': '对比度不足', 'saturated': '峰值过曝', 'at_roi_edge': '峰值靠近 ROI 边缘',
           'ambiguous': '存在相近的第二峰', 'accepted': '条纹通过',
           'invalid_intersections': '无有效正深度交点', 'invalid_reference_points': '位姿变换无效'}
COUNT_KEYS = ('profiles', 'low_contrast', 'saturated', 'at_roi_edge', 'ambiguous', 'stripe_points',
              'invalid_intersections', 'invalid_reference_points', 'vertex_count')


def frame_vertex_boundaries(report):
    """Build exclusive frame ends in the original PLY vertex order."""
    if 'vertex_order' not in report:
        return None
    frames = report.get('frames')
    if report['vertex_order'] != 'frame_contiguous' or not isinstance(frames, list) or not 1 <= len(frames) <= 100000:
        raise ValueError('重建报告的点云顶点顺序无效')
    ends = []
    end = 0
    for frame in frames:
        count = frame.get('vertex_count') if isinstance(frame, dict) else None
        if type(count) is not int or count < 0:
            raise ValueError('重建报告的逐帧顶点数量无效')
        end += count
        ends.append(end)
    if end != report['vertex_count'] or end > 100_000_000:
        raise ValueError('逐帧顶点总数与点云不符')
    return ends


def frame_stripe_profiles(report):
    if 'laser_channels' not in report:
        return {None: _stripe_profile({'stripe': report.get('stripe')}, report['image_size'])}
    channels = report['laser_channels']
    if not isinstance(channels, dict) or not 2 <= len(channels) <= 16 or any(not key.strip() for key in channels):
        raise ValueError('重建报告的多路激光配置无效')
    if any(not isinstance(entry, dict) for entry in channels.values()):
        raise ValueError('重建报告的光路配置无效')
    return {key: _stripe_profile(entry, report['image_size']) for key, entry in channels.items()}


def review_frames(report):
    """Reject inconsistent report counters rather than displaying invented diagnostics."""
    frames = report.get('frames')
    size = report.get('image_size')
    if (not isinstance(frames, list) or not 1 <= len(frames) <= 100000
            or not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or not 1 <= v <= 65536 for v in size)
            or report.get('source') not in ('demo', 'hardware')):
        raise ValueError('报告缺少完整逐帧统计或有效图像尺寸')
    profiles = frame_stripe_profiles(report)
    profile_counts = {key: profile['roi'][3 if profile['scan_axis'] == 'rows' else 2]
                      for key, profile in profiles.items()}
    seen = set()
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError('逐帧统计格式无效')
        key = frame.get('frame_id')
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError('逐帧统计缺少帧标识或含重复帧')
        seen.add(key)
        if not isinstance(frame.get('image_sha256'), str) or not re.fullmatch('[0-9a-f]{64}', frame['image_sha256']):
            raise ValueError('报告缺少原图哈希')
        if any(type(frame.get(k)) is not int or frame[k] < 0 for k in COUNT_KEYS):
            raise ValueError('逐帧统计含无效计数')
        channel = frame.get('laser_id')
        if (channel is not None and not isinstance(channel, str)) or channel not in profile_counts:
            raise ValueError('逐帧激光编号没有对应的条纹配置')
        expected_profiles = profile_counts[channel]
        if (frame['profiles'] != expected_profiles
                or sum(frame[k] for k in COUNT_KEYS[1:6]) != expected_profiles
                or frame['stripe_points'] != frame['invalid_intersections'] + frame['invalid_reference_points'] + frame['vertex_count']
                or frame.get('status') != ('accepted' if frame['vertex_count'] else 'no_valid_points')):
            raise ValueError('逐帧统计计数不一致')
    accepted = sum(bool(frame['vertex_count']) for frame in frames)
    if (report.get('accepted_frames') != accepted or report.get('rejected_frames') != len(frames) - accepted
            or report.get('vertex_count') != sum(f['vertex_count'] for f in frames)):
        raise ValueError('逐帧统计与重建汇总不一致')
    return frames


def reason_summary(frame):
    parts = [f'{REASONS[key]} {frame[key]}' for key in REASONS if key != 'accepted' and frame.get(key)]
    return '；'.join(parts) if parts else '无剔除剖面或交点'


def _input_candidate(report, name):
    item = report.get('inputs', {}).get(name, {})
    directory = Path(report['result_path']).resolve().parent
    raw = item.get('path')
    if isinstance(raw, str) and raw:
        path = (directory / raw).resolve()
        if path.is_file():
            return path
    relative = item.get('relative_path')
    if isinstance(relative, str) and relative and not Path(relative).is_absolute():
        path = (directory / relative).resolve()
        if path.is_file():
            return path
    return None


def manifest_candidate(report):
    path = _input_candidate(report, 'manifest')
    if path is None:
        raise FileNotFoundError('找不到原图会话，请点击“重新定位原图会话”，选择对应的 manifest.jsonl。')
    return path


def _vertex_pixel(report, frame, profile, pixels, manifest_path, vertex, cancel_event):
    ends = frame_vertex_boundaries(report)
    if not ends or type(vertex) is not int or not 0 <= vertex < ends[-1]:
        raise ValueError('顶点编号不属于当前点云')
    index = bisect_right(ends, vertex)
    if report['frames'][index]['frame_id'] != frame['frame_id']:
        raise ValueError('顶点编号不属于当前帧')
    offset = vertex - (ends[index] - frame['vertex_count'])
    inputs = report['inputs']
    paths = {}
    for key, label in (('intrinsics', '相机内参'), ('geometry', '几何文件'), ('laser_calibration', '光平面报告')):
        if key == 'laser_calibration' and key not in inputs:
            continue
        path = _input_candidate(report, key)
        if path is None:
            raise FileNotFoundError(f'找不到本次重建的{label}')
        paths[key] = path
    prepared = prepare_reconstruction(manifest_path, paths['intrinsics'], paths['geometry'],
                                      laser_calibration_path=paths.get('laser_calibration'),
                                      cancel_event=cancel_event)
    if any(inputs.get(key, {}).get('sha256') != value['sha256'] for key, value in prepared['inputs'].items()):
        raise ValueError('复算输入的 SHA256 与重建报告不一致')
    channel, prepared_profile = _frame_stripe_profile(prepared, frame['frame_id'])
    if channel != frame.get('laser_id') or profile != prepared_profile:
        raise ValueError('条纹参数或激光编号与重建输入不一致')
    points, indices, camera_count = _project_frame(prepared, frame['frame_id'], channel, pixels)
    if (len(points) != frame['vertex_count'] or len(pixels) - camera_count != frame['invalid_intersections']
            or camera_count - len(points) != frame['invalid_reference_points']):
        raise ValueError('复算的交点和剔除统计与重建报告不一致')
    checkpoint(cancel_event)
    return tuple(map(float, pixels[indices[offset]]))


def inspect_frame(report, frame_id, manifest_path=None, *, cancel_event=None, vertex=None):
    checkpoint(cancel_event)
    frames = {frame['frame_id']: frame for frame in review_frames(report)}
    if frame_id not in frames:
        raise ValueError('所选帧不属于本次重建报告')
    path = Path(manifest_path).resolve() if manifest_path else manifest_candidate(report)
    records, digest = _load_manifest(path)
    expected_hash = report.get('inputs', {}).get('manifest', {}).get('sha256')
    if digest != expected_hash:
        raise ValueError('所选采集清单与本次重建的 SHA256 不一致，未载入其他会话')
    if set(records) != set(frames):
        raise ValueError('采集清单帧列表与重建报告不一致')
    for key, record in records.items():
        if (record['image_sha256'] != frames[key]['image_sha256']
                or record.get('source') != report['source'] or record.get('serial') != report.get('camera_serial')):
            raise ValueError('采集清单的原图身份与报告不一致')
    checkpoint(cancel_event)
    gray = _read_frame(records[frame_id], path.parent, report['image_size'], report.get('camera_serial'))
    checkpoint(cancel_event)
    channel = frames[frame_id].get('laser_id')
    if 'laser_channels' in report:
        annotation = read_declared_laser(records[frame_id])
        if not annotation or annotation.get('laser_id') != channel:
            raise ValueError('逐帧激光编号与采集清单不一致')
    profile = frame_stripe_profiles(report)[channel]
    pixels, counts, details = extract_stripe(gray, profile, return_details=True)
    checkpoint(cancel_event)
    differences = {key: dict(report=frames[frame_id][key], replay=value)
                   for key, value in counts.items() if frames[frame_id][key] != value}
    result = dict(frame_id=frame_id, gray=gray, pixels=pixels, details=details, profile=profile,
                  counts=counts, replay_matches=not differences, differences=differences,
                  record=records[frame_id], manifest_path=str(path))
    if vertex is not None:
        result['vertex'] = vertex
        try:
            if differences:
                raise ValueError('复算条纹统计与重建报告不一致')
            result['vertex_pixel'] = _vertex_pixel(report, frames[frame_id], profile, pixels, path, vertex, cancel_event)
        except (OSError, ValueError) as exc:
            result['vertex_error'] = str(exc)
    return result
