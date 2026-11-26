"""Read-only reconstruction readiness checks with immutable per-item evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import ROOT, run_id, utc_now
from .reconstruction import (_frame_stripe_profile, _json_file, _load_manifest, _read_frame,
                             extract_stripe, prepare_reconstruction)
from .task_control import checkpoint


INPUT_LABELS = {'manifest': '采集清单', 'intrinsics': '相机内参', 'geometry': '几何文件',
                'laser_calibration': '光平面报告'}
STRIPE_SCOPE = 'input_integrity_compatibility_and_stripe_detection'


def compatibility_error_hint(error):
    message = str(error)
    for token, hint in (
        ('缺少单路开光标注', '多路重建的每帧都需要采集时填写的单路激光编号。'),
        ('没有对应的光平面报告', '补充对应编号的标定报告后重新组合多路光平面。'),
        ('所选输入要求', '选择与采集标注一致的单路激光会话和光平面。'),
        ('采集清单已变化', '采集清单与生成几何时不同。请重新打开转台扫描几何设置，核对角度后保存。'),
        ('转台几何使用了另一份相机内参', '请选择轴标定时使用的内参，或载入与当前内参匹配的轴报告并重新生成几何。'),
        ('光平面报告已改变', '光平面文件与交接时不同，请回到标定页重新载入并核对报告，再传入重建。'),
        ('different camera intrinsics', '光平面报告使用了另一份内参；请选择标定该光平面时使用的内参文件。'),
        ('Select a laser calibration report', '光平面同时来自独立报告和几何文件；请只保留一个来源。'),
        ('source, camera serial or image size', '光平面报告与扫描的来源、相机或分辨率不匹配。'),
        ('different sources', '演示与实机数据不能混用，请选择相同来源的数据和标定。'),
        ('only hardware or only demo', '采集清单混合了不同来源，或缺少来源标识。'),
        ('Pose image SHA-256', '位姿绑定的原图与当前清单不同；请为当前会话重新准备几何文件。'),
        ('Missing independent pose', '部分采集帧没有独立位姿；请补齐几何文件中的对应帧。'),
        ('unknown frame', '几何文件含有不属于当前会话的帧，请选择对应会话的几何文件。'),
        ('proper rigid transform', '位姿不是有效刚体变换，请检查旋转矩阵、平移单位和最后一行。'),
        ('stripe.roi', '条纹检测范围超出原图或格式无效，请修正几何中的检测范围。'),
        ('stripe.min_contrast', '条纹最低对比度必须大于 0 且小于 255 DN。'),
        ('schema_version', '文件版本不受支持，请选择本软件生成的对应文件。'),
    ):
        if token in message:
            return hint
    return '输入之间不匹配或参数无效；核对下方详细原因，修正后重新检查。'


def frame_error_hint(error):
    message = str(error)
    for token, hint in (
        ('SHA-256', '原图内容与记录不符；请恢复匹配的原图，或重新采集并准备配套几何。'),
        ('serial', '该帧相机序列号与内参不一致，请选择对应相机的标定和原图。'),
        ('dimensions', '图像尺寸与内参不一致，请核对分辨率和采集窗口。'),
        ('window', '采集窗口与标定全幅不一致，请核对裁剪设置。'),
        ('Mono8', '图像不符合 Mono8 灰度输入要求，请核对原图格式。'),
    ):
        if token in message:
            return hint
    if isinstance(error, FileNotFoundError):
        return '原图文件缺失；请恢复会话目录和原图，再重新检查。'
    return '原图无法读取或记录无效，请检查下方详细原因。'


def check_reconstruction_inputs(manifest_path, intrinsics_path, geometry_path, *,
                                laser_calibration_path=None, output_root=None,
                                expected_laser_sha256=None, inspect_stripes=False, cancel_event=None, on_progress=None):
    """Validate inputs and optionally measure stripe detections using reconstruction settings."""
    checkpoint(cancel_event, on_progress, message='检查输入文件')
    paths = dict(manifest=manifest_path, intrinsics=intrinsics_path, geometry=geometry_path)
    if laser_calibration_path is not None:
        paths['laser_calibration'] = laser_calibration_path
    checks, inputs = [], {}

    def add(category, name, status, detail, **extra):
        checks.append(dict(category=category, name=name, status=status, detail=detail, **extra))

    for key, value in paths.items():
        checkpoint(cancel_event)
        path = Path(value).resolve()
        try:
            _, digest = _load_manifest(path) if key == 'manifest' else _json_file(path, INPUT_LABELS[key])
        except (OSError, ValueError, TypeError, KeyError) as exc:
            add('输入文件', INPUT_LABELS[key], 'failed', '文件缺失、无法读取或格式无效，请重新选择。',
                path=str(path), diagnostic=str(exc))
        else:
            inputs[key] = dict(path=str(path), sha256=digest)
            add('输入文件', INPUT_LABELS[key], 'passed', '文件可读取，结构已解析。', path=str(path), sha256=digest)

    prepared = None
    if len(inputs) == len(paths):
        try:
            prepared = prepare_reconstruction(manifest_path, intrinsics_path, geometry_path,
                                              laser_calibration_path=laser_calibration_path, expected_laser_sha256=expected_laser_sha256,
                                              cancel_event=cancel_event)
            if prepared['inputs'] != inputs:
                raise ValueError('输入文件在检查期间发生变化，请重新检查')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            prepared = None
            add('兼容性', '标定、条纹设置与逐帧位姿', 'failed',
                compatibility_error_hint(exc), diagnostic=str(exc))
        else:
            add('兼容性', '标定、条纹设置与逐帧位姿', 'passed',
                '相机来源、标定身份、平面、条纹范围和逐帧刚体位姿通过重建规则校验。')
    else:
        add('兼容性', '标定、条纹设置与逐帧位姿', 'skipped', '请先修复输入文件问题。')

    stripe_checked = zero_stripe_frames = 0
    if prepared:
        records = prepared['records']
        progress_message = '逐帧核对原图并检测条纹' if inspect_stripes else '逐帧核对原图'
        for index, (key, record) in enumerate(records.items()):
            checkpoint(cancel_event, on_progress, index, len(records), progress_message)
            name = f'第 {index + 1} 帧'
            extra = dict(frame_id=key, path=str(record.get('image_path', '')), sha256=record['image_sha256'])
            if inspect_stripes:
                channel, profile = _frame_stripe_profile(prepared, key)
                extra['laser_id'] = channel if channel is not None else prepared['laser_id']
            try:
                gray = _read_frame(record, prepared['manifest_path'].parent, prepared['size'], prepared['serial'])
            except (OSError, ValueError, TypeError, KeyError) as exc:
                add('原图', name, 'failed', frame_error_hint(exc), diagnostic=str(exc), **extra)
                if inspect_stripes:
                    add('条纹', name, 'skipped', '原图核对失败，修复后可检测条纹。', **extra)
                continue
            add('原图', name, 'passed', '原图哈希、Mono8、尺寸和相机身份一致。', **extra)
            if inspect_stripes:
                checkpoint(cancel_event)
                _, counts = extract_stripe(gray, profile)
                stripe_checked += 1
                points, profiles = counts['stripe_points'], counts['profiles']
                zero_stripe_frames += points == 0
                detection = '检出条纹' if points else '未检出条纹'
                detail = (f'{extra["laser_id"]} · {detection} {points}/{profiles}（{points / profiles:.1%}）'
                          f' · 低对比 {counts["low_contrast"]} · 饱和 {counts["saturated"]}'
                          f' · ROI 边缘 {counts["at_roi_edge"]} · 多峰 {counts["ambiguous"]}')
                add('条纹', name, 'passed' if points else 'failed', detail, stripe_counts=counts, **extra)
        checkpoint(cancel_event, on_progress, len(records), len(records), '复核输入文件未改变')
        for key, item in inputs.items():
            try:
                if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError('输入文件在检查期间发生变化')
            except (OSError, ValueError) as exc:
                add('一致性', INPUT_LABELS[key], 'failed', '输入文件已变化或无法再次读取，请重新检查。',
                    path=item['path'], diagnostic=str(exc))
    else:
        add('原图', '逐帧原图检查', 'skipped', '标定或几何尚未通过，未据不匹配的参数判断原图。')
        if inspect_stripes:
            add('条纹', '逐帧条纹检测', 'skipped', '标定或几何尚未通过，修复后可检测条纹。')

    checkpoint(cancel_event, on_progress, message='保存检查记录')
    identifier = 'check_' + run_id()
    root = Path(output_root) if output_root else ROOT / 'results' / 'reconstruction_checks'
    destination = root.resolve() / identifier
    report = dict(schema_version=1, run_id=identifier, created_utc=utc_now(),
                  status='passed' if all(row['status'] == 'passed' for row in checks) else 'failed',
                  scope=STRIPE_SCOPE if inspect_stripes else 'input_integrity_and_compatibility_only',
                  inputs=inputs, checks=checks,
                  checked_frames=sum(row['category'] == '原图' and row['status'] != 'skipped' for row in checks),
                  source=prepared['source'] if prepared else None,
                  result_path=str(destination / 'report.json'))
    if prepared and prepared['scan_coverage'] is not None:
        report['scan_coverage'] = prepared['scan_coverage']
    if prepared and prepared['channels']:
        report['laser_frame_counts'] = dict(Counter(prepared['laser_assignment'].values()))
    if inspect_stripes:
        report['stripe_summary'] = dict(checked_frames=stripe_checked, zero_stripe_frames=zero_stripe_frames)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.check_', dir=root) as temporary:
        staging = Path(temporary)
        (staging / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                           encoding='utf-8')
        checkpoint(cancel_event)
        staging.rename(destination)
    return report
