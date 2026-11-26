"""Reconstruct a fixed reference-frame cloud from recorded Mono8 captures."""
import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import ROOT, run_id, utc_now
from .task_control import checkpoint
from .camera_window import require_full_window
from .session_paths import session_image_path
from .laser_capture import check_laser_frame, read_declared_laser


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _json_file(path, label):
    content = path.read_bytes()
    try:
        value = _object(json.loads(content), label)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid {label}: {path}") from exc
    return value, hashlib.sha256(content).hexdigest()


def _array(value, label, shape=None):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must contain numbers") from exc
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        raise ValueError(f"{label} has an invalid shape or non-finite values")
    return array


def _camera(intrinsics):
    size = intrinsics.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Camera intrinsics need a positive image_size [width, height]")
    if intrinsics.get("model") != "OpenCV pinhole + Brown distortion":
        raise ValueError("Camera intrinsics must use the OpenCV pinhole + Brown distortion model")
    matrix = _array(intrinsics.get("camera_matrix"), "Camera matrix", (3, 3))
    if (min(matrix[0, 0], matrix[1, 1]) <= 0 or matrix[0, 1] != 0 or matrix[1, 0] != 0
            or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError("Camera matrix must have positive focal lengths, zero skew and last row [0, 0, 1]")
    distortion = _array(intrinsics.get("distortion"), "Camera distortion")
    if distortion.ndim != 1 or distortion.size not in (4, 5, 8, 12, 14):
        raise ValueError("Camera distortion must be a flat OpenCV coefficient vector")
    return size, matrix, distortion


def _laser_plane(geometry):
    plane = _object(geometry.get("laser_plane"), "laser_plane")
    laser_id = plane.get("laser_id")
    if not isinstance(laser_id, str) or not laser_id.strip():
        raise ValueError("laser_plane requires an identified laser_id")
    coefficients = _array(plane.get("coefficients"), "Laser plane [nx, ny, nz, d]", (4,))
    normal_length = np.linalg.norm(coefficients[:3])
    if not np.isfinite(normal_length) or normal_length == 0 or coefficients[3] == 0:
        raise ValueError("Laser plane must have a nonzero normal and offset from the camera center")
    coefficients /= normal_length
    if not np.isfinite(coefficients).all():
        raise ValueError("Laser plane coefficients cannot be normalized")
    return laser_id, coefficients


def _stripe_profile(geometry, size):
    stripe = _object(geometry.get("stripe"), "stripe")
    axis = stripe.get("scan_axis", "rows")
    if axis not in ("rows", "columns"):
        raise ValueError("stripe.scan_axis must be rows or columns")
    contrast = stripe.get("min_contrast")
    if type(contrast) not in (int, float) or not 0 < contrast < 255:
        raise ValueError("stripe.min_contrast must be greater than 0 and below 255 DN")
    width, height = size
    roi = stripe.get("roi", [0, 0, width, height])
    if not isinstance(roi, list) or len(roi) != 4 or any(type(n) is not int for n in roi):
        raise ValueError("stripe.roi must contain integer [x, y, width, height] values")
    x, y, w, h = roi
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("stripe.roi exceeds the raw image")
    if (w if axis == "rows" else h) < 5:
        raise ValueError("stripe.roi needs at least five pixels across the stripe")
    return {"scan_axis": axis, "roi": roi, "min_contrast": contrast}


def _frame_id(record, label):
    key = record.get("frame_id")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{label} requires a frame_id")
    digest = record.get("image_sha256")
    if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{label} {key} requires a lowercase image SHA-256")
    return key


def _load_manifest(path):
    content = path.read_bytes()
    records = {}
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        label = f"Manifest line {line_number}"
        try:
            record = _object(json.loads(line), label)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"{label} is not a valid JSON object") from exc
        key = _frame_id(record, label)
        if key in records:
            raise ValueError(f"Duplicate capture frame_id: {key}")
        records[key] = record
    if not records:
        raise ValueError("Capture manifest contains no frames")
    return records, hashlib.sha256(content).hexdigest()


def _capture_source(records, intrinsics):
    source = next(iter(records.values())).get("source")
    if source not in ("hardware", "demo") or any(record.get("source") != source for record in records.values()):
        raise ValueError("Capture manifest must contain only hardware or only demo frames")
    calibration_source = intrinsics.get("source")
    if calibration_source in ("hardware", "demo") and calibration_source != source:
        raise ValueError("Camera intrinsics and capture manifest have different sources")
    serial = intrinsics.get("serial")
    if source == "hardware" and (not isinstance(serial, str) or not serial.strip()):
        raise ValueError("Hardware captures require camera intrinsics with a camera serial")
    return source, serial


def _pose_transforms(geometry, records, source):
    poses = geometry.get("poses")
    if not isinstance(poses, list):
        raise ValueError("Geometry requires a poses list tied to capture frame IDs and hashes")
    expected_source = "synthetic" if source == "demo" else "independent_measurement"
    transforms = {}
    for pose in poses:
        pose = _object(pose, "Pose")
        key = _frame_id(pose, "Pose")
        if key in transforms:
            raise ValueError(f"Duplicate pose for frame {key}")
        if key not in records:
            raise ValueError(f"Pose refers to an unknown frame: {key}")
        if pose["image_sha256"] != records[key]["image_sha256"]:
            raise ValueError(f"Pose image SHA-256 differs from the manifest for frame {key}")
        if pose.get("source") != expected_source:
            raise ValueError(f"Pose for frame {key} requires source '{expected_source}'")
        matrix = _array(pose.get("reference_from_camera"), f"Pose matrix for frame {key}", (4, 4))
        rotation = matrix[:3, :3]
        if (not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-6)):
            raise ValueError(f"Pose for frame {key} must be a proper rigid transform")
        transforms[key] = matrix
    if len(transforms) != len(records):
        missing = next(key for key in records if key not in transforms)
        raise ValueError(f"Missing independent pose for frame {missing}")
    return transforms, expected_source


def _read_frame(record, directory, size, serial, *, require_full=True):
    key = record["frame_id"]
    if record.get("pixel_format") != "Mono8":
        raise ValueError(f"Frame {key} is not recorded as Mono8")
    dimensions = [record.get("width"), record.get("height")]
    if any(type(n) is not int for n in dimensions) or dimensions != size:
        raise ValueError(f"Frame {key} manifest dimensions differ from camera intrinsics")
    if record.get("serial") != serial:
        raise ValueError(f"Frame {key} camera serial differs from camera intrinsics")
    settings = record.get("settings_readback")
    if require_full and isinstance(settings, dict) and settings.get("capture_window") not in (None, [0, 0, *size]):
        raise ValueError(f"Frame {key} acquisition window differs from the calibrated full frame")
    if require_full:
        require_full_window(record, size)
    path = session_image_path(directory, record)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != record["image_sha256"]:
        raise ValueError(f"Frame {key} image SHA-256 does not match: {path}")
    gray = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if content else None
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"Frame {key} image must decode to one uint8 Mono8 channel: {path}")
    if gray.shape != (size[1], size[0]):
        raise ValueError(f"Frame {key} decoded dimensions differ from camera intrinsics")
    return gray


def extract_stripe(gray, profile, *, return_details=False):
    """Find one narrow, isolated subpixel peak in each usable cross-section."""
    x, y, w, h = profile["roi"]
    rows = profile["scan_axis"] == "rows"
    crop = gray[y:y + h, x:x + w]
    profiles = crop if rows else crop.T
    minimum = profile["min_contrast"]
    background = np.median(profiles, axis=1)
    peaks = profiles.argmax(axis=1)
    points = []
    details = []
    counts = {"profiles": len(profiles), "low_contrast": 0, "saturated": 0,
              "at_roi_edge": 0, "ambiguous": 0, "stripe_points": 0}
    for index, (line, peak, baseline) in enumerate(zip(profiles, peaks, background)):
        strength = line[peak] - baseline
        def mark(status, center=None):
            if return_details:
                details.append(dict(profile_index=index, status=status, peak_value=float(line[peak]),
                                    background=float(baseline), contrast=float(strength),
                                    peak_pixel=[int(x + peak), y + index] if rows else [x + index, int(y + peak)],
                                    center_pixel=center))
        if strength < minimum:
            counts["low_contrast"] += 1
            mark('low_contrast')
            continue
        if line[peak] == 255:
            counts["saturated"] += 1
            mark('saturated')
            continue
        start, end = peak - 2, peak + 3
        if start < 0 or end > len(line):
            counts["at_roi_edge"] += 1
            mark('at_roi_edge')
            continue
        other = max(line[:start].max(initial=0), line[end:].max(initial=0)) - baseline
        if other >= max(minimum, 0.8 * strength):
            counts["ambiguous"] += 1
            mark('ambiguous')
            continue
        weights = np.maximum(line[start:end] - baseline, 0)
        center = start + np.dot(weights, np.arange(5)) / weights.sum()
        point = (float(x + center), y + index) if rows else (x + index, float(y + center))
        points.append(point)
        mark('accepted', list(point))
    counts["stripe_points"] = len(points)
    result = (np.asarray(points, dtype=np.float64).reshape(-1, 2), counts)
    return (*result, details) if return_details else result


def intersect_camera_rays(pixels, matrix, distortion, plane):
    """Undistort raw OpenCV pixels and keep finite, positive-depth intersections."""
    points, _ = _indexed_ray_intersections(pixels, matrix, distortion, plane)
    return points


def _indexed_ray_intersections(pixels, matrix, distortion, plane):
    if not len(pixels):
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.intp)
    xy = cv2.undistortPoints(pixels.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    rays = np.column_stack((xy, np.ones(len(xy))))
    denominator = rays @ plane[:3]
    usable = np.isfinite(rays).all(axis=1) & (np.abs(denominator) > 1e-10 * np.linalg.norm(rays, axis=1))
    with np.errstate(over="ignore", invalid="ignore"):
        depth = -plane[3] / denominator[usable]
        points = rays[usable] * depth[:, None]
    valid = (depth > 0) & np.isfinite(points).all(axis=1)
    return points[valid], np.flatnonzero(usable)[valid]


def _write_cloud(path, points, cancel_event=None, on_progress=None):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\ncomment reference frame; units millimetres\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\nend_header\n")
        for start in range(0, len(points), 10000):
            checkpoint(cancel_event, on_progress, start, len(points), '写入点云')
            np.savetxt(stream, points[start:start + 10000], fmt="%.12g")


@contextmanager
def _output_staging(root):
    created = False
    try:
        root.mkdir(parents=True)
        created = True
    except FileExistsError:
        pass
    try:
        with TemporaryDirectory(prefix='.reconstruction_', dir=root) as temporary:
            yield Path(temporary)
    finally:
        if created:
            try:
                root.rmdir()  # Only removes this run's empty container, never committed results.
            except OSError:
                pass


def prepare_reconstruction(manifest_path, intrinsics_path, geometry_path, *, laser_calibration_path=None,
                           expected_laser_sha256=None, cancel_event=None):
    """Shared metadata validation for preflight and reconstruction; does not read raw frames."""
    manifest_path, intrinsics_path, geometry_path = (
        Path(path).resolve() for path in (manifest_path, intrinsics_path, geometry_path)
    )
    records, manifest_hash = _load_manifest(manifest_path)
    intrinsics, intrinsics_hash = _json_file(intrinsics_path, "camera intrinsics")
    geometry, geometry_hash = _json_file(geometry_path, "reconstruction geometry")
    rotary = None
    if type(geometry.get("schema_version")) is not int or geometry["schema_version"] != 1:
        raise ValueError("Reconstruction geometry requires schema_version 1")
    if 'rotary_measurement' in geometry:
        rotary = _object(geometry['rotary_measurement'], '转台测量记录')
        if rotary.get('manifest_sha256') != manifest_hash:
            raise ValueError('采集清单已变化，请按当前清单重新生成转台扫描几何')
        if 'axis_calibration' in rotary:
            binding = _object(rotary['axis_calibration'], '旋转轴标定引用')
            if binding.get('intrinsics_sha256') != intrinsics_hash:
                raise ValueError('转台几何使用了另一份相机内参，请选择轴标定时的内参或重新生成几何')
    source, serial = _capture_source(records, intrinsics)
    size, matrix, distortion = _camera(intrinsics)
    inputs = {"manifest": {"path": str(manifest_path), "sha256": manifest_hash},
              "intrinsics": {"path": str(intrinsics_path), "sha256": intrinsics_hash},
              "geometry": {"path": str(geometry_path), "sha256": geometry_hash}}
    laser_settings = geometry
    channels = None
    if expected_laser_sha256 is not None and laser_calibration_path is None:
        raise ValueError('缺少已绑定的光平面报告，请重新传入标定结果')
    if laser_calibration_path is not None:
        if "laser_plane" in geometry:
            raise ValueError("Select a laser calibration report or supply laser_plane in geometry")
        path = Path(laser_calibration_path).resolve()
        calibration, calibration_hash = _json_file(path, "laser calibration report")
        if expected_laser_sha256 is not None and calibration_hash != expected_laser_sha256:
            raise ValueError('光平面报告已改变，与交接时的结果不一致；请重新载入标定报告并传入重建')
        if type(calibration.get("schema_version")) is not int or calibration["schema_version"] != 1:
            raise ValueError("Laser calibration report requires schema_version 1")
        bundle = calibration.get('kind') == 'luma_laser_bundle'
        if ((not bundle and calibration.get("status") != "completed") or calibration.get("units") != "mm"
                or calibration.get("coordinate_frame") != "OpenCV camera frame"):
            raise ValueError("Laser calibration must be completed in the OpenCV camera frame in millimetres")
        if (calibration.get("source") != source or calibration.get("camera_serial") != serial
                or calibration.get("image_size") != size):
            raise ValueError("Laser calibration source, camera serial or image size differs from the scan")
        if bundle:
            calibration_intrinsics_hash = calibration.get('intrinsics_sha256')
        else:
            calibration_inputs = _object(calibration.get("inputs"), "Laser calibration inputs")
            calibration_intrinsics_hash = _object(calibration_inputs.get("intrinsics"), "Laser calibration intrinsics input").get('sha256')
        if calibration_intrinsics_hash != intrinsics_hash:
            raise ValueError("Laser calibration used different camera intrinsics (SHA-256 mismatch)")
        if bundle:
            if 'stripe' in geometry:
                raise ValueError('多路光平面使用各自的条纹参数，请移除几何文件中的统一 stripe 设置')
            channels = _bundle_channels(calibration, size)
            overrides = _object(geometry.get('stripe_by_laser', {}), '逐路条纹参数')
            for key, stripe in overrides.items():
                if key not in channels:
                    raise ValueError(f'条纹设置的激光 {key} 不在所选多路光平面中')
                channels[key]['stripe'] = _stripe_profile({'stripe': stripe}, size)
        else:
            laser_settings = {"laser_plane": calibration.get("laser_plane"),
                              "stripe": geometry.get("stripe", calibration.get("stripe"))}
        inputs["laser_calibration"] = {"path": str(path), "sha256": calibration_hash}
    assignment = {}
    if channels is None:
        if 'stripe_by_laser' in geometry:
            raise ValueError('逐路条纹设置需要多路光平面文件')
        laser_id, plane = _laser_plane(laser_settings)
        profile = _stripe_profile(laser_settings, size)
        for record in records.values():
            checkpoint(cancel_event)
            check_laser_frame(record, 'on', laser_id)
    else:
        laser_id = plane = profile = None
        for key, record in records.items():
            checkpoint(cancel_event)
            annotation = read_declared_laser(record)
            if not annotation or annotation['state'] != 'on':
                raise ValueError(f'帧 {key} 缺少单路开光标注，多路重建需要逐帧选择光平面')
            channel = annotation['laser_id']
            if channel not in channels:
                raise ValueError(f'帧 {key} 的激光 {channel} 没有对应的光平面报告')
            assignment[key] = channel
    transforms, pose_source = _pose_transforms(geometry, records, source)
    from .scan_coverage import scan_coverage
    coverage = scan_coverage(manifest_path, records, cancel_event)
    rotary_angles = {}
    if rotary is not None:
        from .rotary_geometry import ANGLE_INPUT_LABELS, rotary_transforms
        measured = {station['frame_id']: station['measured_deg'] for station in coverage['stations']} if coverage else {}
        for pose in geometry['poses']:
            checkpoint(cancel_event)
            key, angle = pose['frame_id'], pose.get('measured_output_deg')
            origin = pose.get('angle_input', 'unspecified')
            if not isinstance(origin, str) or origin not in ANGLE_INPUT_LABELS:
                raise ValueError(f'帧 {key} 的角度来源无效')
            if angle is None and origin == 'unspecified':
                continue
            if type(angle) not in (int, float) or not np.isfinite(angle):
                raise ValueError(f'帧 {key} 的重建角度无效')
            if origin == 'scan_record' and measured.get(key) != angle:
                raise ValueError(f'帧 {key} 的使用角度与扫描记录不符')
            rotary_angles[key] = dict(reconstruction_angle_deg=angle, reconstruction_angle_input=origin)
        verified = [key for key, item in rotary_angles.items() if item['reconstruction_angle_input'] != 'unspecified']
        if verified:
            expected, _ = rotary_transforms(rotary['point_camera_mm'], rotary['axis_camera'],
                [rotary_angles[key]['reconstruction_angle_deg'] for key in verified], rotary['reference_deg'])
            for key, matrix_for_angle in zip(verified, expected):
                checkpoint(cancel_event)
                if not np.allclose(transforms[key], matrix_for_angle, rtol=1e-10, atol=1e-8):
                    raise ValueError(f'帧 {key} 的重建角度与位姿变换不一致')

    return dict(manifest_path=manifest_path, records=records, source=source, serial=serial,
                size=size, matrix=matrix, distortion=distortion, inputs=inputs, laser_id=laser_id,
                plane=plane, profile=profile, transforms=transforms, pose_source=pose_source, scan_coverage=coverage,
                channels=channels, laser_assignment=assignment, rotary_angles=rotary_angles)


def _bundle_channels(calibration, size):
    entries = calibration.get('channels')
    if not isinstance(entries, list) or not 2 <= len(entries) <= 16:
        raise ValueError('多路光平面文件需要 2 至 16 路标定')
    channels = {}
    for entry in entries:
        entry = _object(entry, '光平面配置')
        laser_id, plane = _laser_plane(entry)
        if laser_id in channels:
            raise ValueError('光平面文件的激光编号重复：' + laser_id)
        reference = _object(entry.get('calibration_report'), '光平面报告引用')
        if (not isinstance(reference.get('path'), str) or not reference['path']
                or not isinstance(reference.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', reference['sha256'])):
            raise ValueError('光平面报告引用或哈希无效')
        channels[laser_id] = dict(laser_plane_camera=plane.tolist(), stripe=_stripe_profile(entry, size),
                                  calibration_report=reference)
    return channels


def _frame_stripe_profile(prepared, frame_id):
    channels = prepared.get('channels')
    if not channels:
        return None, prepared['profile']
    channel = prepared['laser_assignment'][frame_id]
    return channel, channels[channel]['stripe']


def _project_frame(prepared, frame_id, channel, pixels):
    plane = (np.asarray(prepared['channels'][channel]['laser_plane_camera'])
             if channel is not None else prepared['plane'])
    camera_points, pixel_indices = _indexed_ray_intersections(
        pixels, prepared['matrix'], prepared['distortion'], plane)
    transform = prepared['transforms'][frame_id]
    with np.errstate(over='ignore', invalid='ignore'):
        reference_points = camera_points @ transform[:3, :3].T + transform[:3, 3]
    finite = np.isfinite(reference_points).all(axis=1)
    return reference_points[finite], pixel_indices[finite], len(camera_points)


def run_reconstruction(manifest_path, intrinsics_path, geometry_path, output_root=None, *,
                       laser_calibration_path=None, expected_laser_sha256=None, cancel_event=None, on_progress=None):
    """Reconstruct raw frames with explicit, hash-bound per-frame rigid poses in millimetres."""
    checkpoint(cancel_event, on_progress, message='核对输入文件')
    prepared = prepare_reconstruction(manifest_path, intrinsics_path, geometry_path,
                                      laser_calibration_path=laser_calibration_path, expected_laser_sha256=expected_laser_sha256,
                                      cancel_event=cancel_event)
    manifest_path, records = prepared['manifest_path'], prepared['records']
    source, serial, size = prepared['source'], prepared['serial'], prepared['size']
    inputs, laser_id, plane = prepared['inputs'], prepared['laser_id'], prepared['plane']
    profile, pose_source = prepared['profile'], prepared['pose_source']
    channels = prepared.get('channels')

    identifier = run_id()
    output_root = Path(output_root).resolve() if output_root else ROOT / "results" / "reconstruction"
    destination = output_root / identifier
    for item in inputs.values():
        try:
            item['relative_path'] = Path(os.path.relpath(item['path'], destination)).as_posix()
        except ValueError:
            pass  # Different Windows volumes retain their absolute reference.
    with _output_staging(output_root) as staging:
        from .cloud_writer import StreamingCloud
        frames, accepted = [], 0
        with StreamingCloud(staging / 'cloud.ply', cancel_event, on_progress) as cloud:
            for index, (key, record) in enumerate(records.items()):
                checkpoint(cancel_event, on_progress, index, len(records), '提取条纹并重建')
                gray = _read_frame(record, manifest_path.parent, size, serial)
                channel, frame_profile = _frame_stripe_profile(prepared, key)
                pixels, counts = extract_stripe(gray, frame_profile)
                points, _, camera_count = _project_frame(prepared, key, channel, pixels)
                cloud.append(points, frame_index=index, frame_count=len(records))
                accepted += bool(len(points))
                frames.append(dict(frame_id=key, image_sha256=record['image_sha256'], **counts,
                    invalid_intersections=len(pixels) - camera_count,
                    invalid_reference_points=camera_count - len(points), vertex_count=len(points),
                    status='accepted' if len(points) else 'no_valid_points'))
                if channels:
                    frames[-1]['laser_id'] = channel
                frames[-1].update(prepared.get('rotary_angles', {}).get(key, {}))
            checkpoint(cancel_event, on_progress, len(records), len(records), '图像处理完成')
            cloud.finalize()
        vertices = cloud.count
        status = 'completed' if accepted == len(records) else 'partial' if accepted else 'no_valid_points'
        report = dict(schema_version=1, run_id=identifier, created_utc=utc_now(), status=status,
            source=source, camera_serial=serial, image_size=size, units='mm',
            coordinate_frame='pose-defined fixed reference frame', pose_source=pose_source,
            vertex_order='frame_contiguous',
            vertex_count=vertices,
            accepted_frames=accepted, rejected_frames=len(records) - accepted, frames=frames, inputs=inputs,
            ply_path=str(destination / 'cloud.ply') if vertices else None,
            result_path=str(destination / 'report.json'))
        if channels:
            report['laser_channels'] = channels
        else:
            report.update(laser_id=laser_id, laser_plane_camera=plane.tolist(), stripe=profile)
        coverage = prepared['scan_coverage']
        if coverage is not None:
            for station, frame in zip(coverage['stations'], frames):
                station['vertex_count'] = frame['vertex_count']
            report['scan_coverage'] = coverage
        if vertices:
            from .cloud_io import hash_file
            report['ply_sha256'] = hash_file(staging / 'cloud.ply', cancel_event)
            report['ply_relative_path'] = 'cloud.ply'
        else:
            (staging / 'cloud.ply').unlink()
        (staging / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                              encoding="utf-8")
        checkpoint(cancel_event, on_progress, message='保存结果')
        staging.rename(destination)
    return report
