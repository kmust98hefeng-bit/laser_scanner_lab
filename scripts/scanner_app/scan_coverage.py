"""Capture and point coverage for a reconstruction made from a saved scan."""
import math
from pathlib import Path

from .scan_job import ScanJob, validate_scan_context
from .task_control import checkpoint


def scan_coverage(manifest_path, records, cancel_event=None):
    if not any(row.get('association') == 'verified_station_capture' for row in records.values()):
        return None
    path = Path(manifest_path).parent / 'scan_job.json'
    job = ScanJob.load(path) if path.exists() else None
    stations = []
    identity = None
    for index, (frame_id, row) in enumerate(records.items()):
        checkpoint(cancel_event)
        if row.get('association') != 'verified_station_capture':
            raise ValueError('采集清单混合了逐站扫描与其他图像')
        if job:
            context = job.station_context(row, index)
        else:
            context = row.get('scan_context')
            validate_scan_context(context, row)
        current = (context['job_id'], context['plan_sha256'], context['angle_source'])
        if identity is None:
            identity = current
        if current != identity or context['station_index'] != index:
            raise ValueError('扫描站点身份或顺序不一致')
        stations.append(dict(station=index + 1, frame_id=frame_id, target_deg=context['target_deg'],
                             measured_deg=context['measured_output_deg']))
    return dict(job_id=identity[0], plan_sha256=identity[1], angle_source=identity[2],
                planned_stations=len(job.plan.angles_deg) if job else None, stations=stations,
                pending_targets_deg=list(job.plan.angles_deg[len(stations):]) if job else None)


def coverage_text(coverage, *, reconstructed=False):
    if not isinstance(coverage, dict) or not coverage.get('stations'):
        return ''
    stations = coverage['stations']
    planned = coverage['planned_stations']
    count = len(stations)
    text = f'已采站点 {count}/{planned}' if planned is not None else f'已采站点 {count} · 计划总数未知'
    angles = [row['measured_deg'] for row in stations]
    label = '合成角度' if coverage['angle_source'] == 'synthetic' else '实测台面角度'
    text += f' · {label}范围 {min(angles):.6g}° 至 {max(angles):.6g}°'
    if planned is not None and count < planned:
        text += f' · 待采第 {count + 1} 至 {planned} 站'
    if reconstructed:
        text += f' · 出点站点 {sum(row.get("vertex_count", 0) > 0 for row in stations)}/{count}'
    return text


def validate_report_coverage(coverage, report):
    def angle(value):
        return type(value) in (int, float) and abs(value) <= 2e6 and math.isfinite(value)

    stations, planned, pending = (coverage[key] for key in ('stations', 'planned_stations', 'pending_targets_deg'))
    frames = report['frames']
    expected_source = 'synthetic' if report['source'] == 'demo' else 'independent_measurement'
    if (coverage['angle_source'] != expected_source or not isinstance(stations, list) or not stations
            or not isinstance(frames, list) or len(frames) != len(stations)
            or len(stations) != report['accepted_frames'] + report['rejected_frames']
            or (planned is None and pending is not None)
            or (planned is not None and (type(planned) is not int or not len(stations) <= planned <= 10000
                or not isinstance(pending, list) or len(pending) != planned - len(stations)
                or not all(map(angle, pending))))):
        raise ValueError('重建报告的扫描覆盖范围无效')
    for index, (station, frame) in enumerate(zip(stations, frames), 1):
        if (station['station'] != index or station['frame_id'] != frame['frame_id']
                or not angle(station['target_deg']) or not angle(station['measured_deg'])
                or type(station['vertex_count']) is not int or station['vertex_count'] < 0
                or station['vertex_count'] != frame['vertex_count']):
            raise ValueError('重建报告的扫描站点与逐帧结果不一致')
    if (sum(station['vertex_count'] > 0 for station in stations) != report['accepted_frames']
            or sum(station['vertex_count'] for station in stations) != report['vertex_count']):
        raise ValueError('重建报告的站点出点统计不一致')
