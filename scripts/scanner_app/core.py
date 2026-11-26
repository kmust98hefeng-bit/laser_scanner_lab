"""Image analysis, immutable acquisition records and intrinsic calibration."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import uuid

import cv2
import numpy as np
from .task_control import checkpoint
from .target_views import MAX_CORNER_DELTA_PX, MIN_FIT_VIEWS, TargetViewIndex, planar_constraint_summary
from luma_runtime import data_root

ROOT = data_root()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]


def image_statistics(gray, roi=None):
    sample = gray
    if roi:
        x, y, w, h = (int(v) for v in roi)
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            raise ValueError("ROI exceeds the raw image")
        sample = gray[y:y + h, x:x + w]
    histogram = np.bincount(sample.ravel(), minlength=256)
    return {"mean": float(sample.mean()), "std": float(sample.std()),
            "saturated_pct": float(histogram[255] * 100 / sample.size),
            "dark_pct": float(histogram[:5].sum() * 100 / sample.size),
            "sharpness": float(cv2.Laplacian(sample, cv2.CV_64F).var()),
            "histogram": histogram.tolist(), "pixels": int(sample.size)}


def detect_board(gray, columns, rows):
    if not 3 <= columns <= 30 or not 3 <= rows <= 30:
        raise ValueError("请先填写实际标定板内角点列数与行数（至少3×3）")
    found, corners = cv2.findChessboardCornersSB(
        gray, (columns, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return {"found": bool(found), "columns": columns, "rows": rows,
            "corners": corners.reshape(-1, 2).tolist() if found else [],
            "image_size": [gray.shape[1], gray.shape[0]],
            "coverage_pct": float(cv2.contourArea(cv2.convexHull(corners.reshape(-1, 2)))
                                   * 100 / gray.size) if found else 0.0}


def detect_circle_grid(gray, columns, rows):
    """Detect an ordered symmetric array of circular dots in a Mono8 image."""
    if not 3 <= columns <= 30 or not 3 <= rows <= 30:
        raise ValueError('请填写实际圆阵列数与行数（至少3×3）')
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0
    params.filterByArea = True
    params.minArea = 20
    params.maxArea = gray.size * .05
    params.filterByCircularity = True
    params.minCircularity = .45
    params.filterByInertia = True
    params.minInertiaRatio = .05
    params.filterByConvexity = False
    detector = cv2.SimpleBlobDetector_create(params)
    for candidate in (gray, cv2.bitwise_not(gray)):
        found, centers = cv2.findCirclesGrid(candidate, (columns, rows),
                                             flags=cv2.CALIB_CB_SYMMETRIC_GRID, blobDetector=detector)
        if found:
            points = centers.reshape(-1, 2)
            grid = points.reshape(rows, columns, 2)
            adjacent = np.concatenate((np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel(),
                                       np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()))
            radius = max(6, round(.35 * float(np.median(adjacent))))
            refined = points.copy()
            height, width = candidate.shape
            for index, point in enumerate(points):
                x, y = np.rint(point).astype(int)
                if not (radius <= x < width - radius and radius <= y < height - radius):
                    continue
                patch = candidate[y-radius:y+radius+1, x-radius:x+radius+1]
                _, binary = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for contour in sorted(contours, key=cv2.contourArea, reverse=True):
                    if len(contour) < 12:
                        continue
                    center, axes, _ = cv2.fitEllipse(contour)
                    if min(axes) < 4 or max(axes) >= 1.9 * radius:
                        continue
                    absolute = np.asarray(center) + [x - radius, y - radius]
                    if np.linalg.norm(absolute - point) <= .35 * radius:
                        refined[index] = absolute
                        break
            return {'found': True, 'columns': columns, 'rows': rows, 'corners': refined.tolist(),
                    'image_size': [width, height],
                    'coverage_pct': float(cv2.contourArea(cv2.convexHull(refined)) * 100 / gray.size)}
    return {'found': False, 'columns': columns, 'rows': rows, 'corners': [],
            'image_size': [gray.shape[1], gray.shape[0]], 'coverage_pct': 0.0}


class SessionStore:
    class UnverifiedIndexWrite(RuntimeError):
        """The index may refer to this attempt's files, so retain them for inspection."""

    def __init__(self, root=None):
        self.root = Path(root) if root else ROOT / "captures" / "workbench"
        self.lock = threading.RLock()
        self.directory = None
        self.count = 0
        self.mode = None

    def new(self, mode, title="手动采集", *, association="manual_capture_latest_unsynchronized_stage_state"):
        with self.lock:
            directory = self.root / (mode + "_" + run_id())
            header = {"session_id": directory.name, "created_utc": utc_now(),
                      "source": mode, "title": title,
                      "association": association}
            contents = json.dumps(header, ensure_ascii=False, indent=2).encode("utf-8")
            raw = directory / "raw"
            self.root.mkdir(parents=True, exist_ok=True)
            directory.mkdir()
            created = []
            try:
                raw.mkdir()
                self._write_new(directory / "session.json", contents, created)
            except BaseException as exc:
                self._discard_created(created, exc)
                try:
                    if raw.exists():
                        raw.rmdir()
                    directory.rmdir()
                except OSError as cleanup_error:
                    raise RuntimeError(f"会话创建失败：{exc}。清理失败：{cleanup_error}") from exc
                raise
            self.directory, self.mode, self.count = directory, mode, 0
            return header

    @staticmethod
    def _write_synced(stream, contents):
        if stream.write(contents) != len(contents):
            raise OSError("未能写入完整文件内容")
        os.fsync(stream.fileno())

    def _write_new(self, path, contents, created):
        with path.open("xb", buffering=0) as stream:
            created.append(path)
            self._write_synced(stream, contents)

    @staticmethod
    def _discard_created(paths, original_error):
        errors = []
        for path in reversed(paths):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(f"{path.name}：{exc}")
        if errors:
            raise RuntimeError(f"保存失败：{original_error}。未能清理：" + "；".join(errors)) from original_error

    def _append_manifest(self, manifest, row):
        committed = False
        try:
            with manifest.open("a+b", buffering=0) as stream:
                offset = stream.seek(0, os.SEEK_END)
                if offset:
                    stream.seek(offset - 1)
                    if stream.read(1) != b"\n":
                        raise RuntimeError("采集清单末尾存在中断记录，请新建会话后再采集")
                try:
                    self._write_synced(stream, row)
                    committed = True
                except BaseException as write_error:
                    try:
                        stream.seek(offset)
                        tail = stream.read(len(row) + 1)
                        if not row.startswith(tail):
                            raise OSError("清单末尾含有其他写入，无法安全截断")
                        stream.truncate(offset)
                        os.fsync(stream.fileno())
                    except OSError as rollback_error:
                        raise self.UnverifiedIndexWrite(
                            f"清单写入失败：{write_error}。无法确认已恢复：{rollback_error}。"
                            "已保留本次原图和元数据供检查。") from write_error
                    raise
        except OSError as close_error:
            if committed:
                raise self.UnverifiedIndexWrite(
                    f"清单已写入，关闭文件时出现错误：{close_error}。已保留本次原图和元数据。") from close_error
            raise

    def save(self, gray, metadata, stage, roi=None, *, scan_context=None):
        if scan_context is not None:
            from .scan_job import validate_scan_context
            validate_scan_context(scan_context, metadata)
        source = metadata.get("source", "hardware")
        ok, encoded = cv2.imencode(".png", gray)
        if not ok:
            raise RuntimeError("PNG编码失败")
        pixels = encoded.tobytes()
        statistics = image_statistics(gray, roi)
        with self.lock:
            if self.directory is None or self.mode != source:
                self.new(source)
            frame_id = uuid.uuid4().hex
            relative_path = Path("raw") / (frame_id + ".png")
            path = self.directory / relative_path
            record = {**metadata, "session_id": self.directory.name, "frame_id": frame_id,
                      "session_frame_count": self.count + 1,
                      "image_path": str(path.resolve()),
                      "image_relative_path": relative_path.as_posix(),
                      "image_sha256": hashlib.sha256(pixels).hexdigest(),
                      "saved_utc": utc_now(), "analysis_roi": roi,
                      "image_statistics": statistics,
                      "stage_state": stage, "stage_measured_output_deg": None,
                      "stage_command_deg": None,
                      "association": "latest_unsynchronized_stage_state",
                      "coordinate_convention": "raw image, zero-based pixel centers"}
            # Association fields belong to the acquisition workflow, never the SDK.
            record.pop('scan_context', None)
            if scan_context is not None:
                record.update(scan_context=scan_context, association='verified_station_capture',
                              stage_measured_output_deg=scan_context['measured_output_deg'],
                              stage_command_deg=scan_context['target_deg'])
            sidecar = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
            row = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            from .storage_capacity import require_capacity, MIB
            require_capacity(self.directory, len(pixels) + len(sidecar) + len(row) + MIB)
            created = []
            try:
                self._write_new(path, pixels, created)
                self._write_new(path.with_suffix(".json"), sidecar, created)
                self._append_manifest(self.directory / "manifest.jsonl", row)
            except self.UnverifiedIndexWrite:
                raise
            except BaseException as exc:
                self._discard_created(created, exc)
                raise
            self.count += 1
            return record

    def records(self, directory, *, cancel_event=None):
        """Read committed rows and identify an interrupted final append without modifying it."""
        directory = Path(directory).resolve()
        manifest = directory / "manifest.jsonl"
        records = []
        seen = set()
        with self.lock:
            try:
                stream = manifest.open("rb")
            except FileNotFoundError:
                return [], False
            with stream:
                remaining = os.fstat(stream.fileno()).st_size
                number = 0
                while remaining > 0:
                    checkpoint(cancel_event)
                    line = stream.readline(min(remaining, 4 * 1024 * 1024 + 1))
                    if not line:
                        raise ValueError('采集清单在读取期间被截短，请刷新重试')
                    remaining -= len(line)
                    number += 1
                    if len(line) > 4 * 1024 * 1024:
                        raise ValueError(f'采集清单第 {number} 行超过 4 MB')
                    if not line.endswith(b"\n"):
                        return records, True
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        frame_id = record["frame_id"]
                        image_path = Path(record["image_path"])
                        digest = record["image_sha256"]
                        if not isinstance(frame_id, str) or not frame_id or frame_id in seen:
                            raise ValueError("缺少帧标识或帧标识重复")
                        if (not isinstance(digest, str) or len(digest) != 64
                                or any(character not in "0123456789abcdef" for character in digest)):
                            raise ValueError("原图 SHA-256 无效")
                        if record.get("image_relative_path") is not None:
                            from .session_paths import session_image_path
                            record["image_path"] = str(session_image_path(directory, record))
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ValueError(f"采集清单第 {number} 行无效：{exc}") from exc
                    seen.add(frame_id)
                    records.append(record)
        checkpoint(cancel_event)
        return records, False

    def sessions(self, *, cancel_event=None):
        from .session_catalog import list_sessions
        return list_sessions(self.root, cancel_event=cancel_event)


def calibrate_intrinsics(records, columns, rows, square_mm, output_root=None, *, target_type='checkerboard',
                         holdout_hashes=(), cancel_event=None, on_progress=None):
    checkpoint(cancel_event, on_progress, message='核对标定数据')
    if not 3 <= columns <= 30 or not 3 <= rows <= 30 or not 0 < square_mm <= 1000:
        raise ValueError("请填写实际标定板规格；方格边长单位为mm")
    detectors = {'checkerboard': detect_board, 'symmetric_circle_grid': detect_circle_grid}
    if target_type not in detectors:
        raise ValueError('Unsupported calibration target')
    records = list(records)
    unique = {r["image_sha256"]: r for r in records}
    holdout_hashes = set(holdout_hashes)
    if not holdout_hashes <= unique.keys():
        raise ValueError("留出集包含不在当前数据集的图像")
    if len(unique.keys() - holdout_hashes) < MIN_FIT_VIEWS:
        raise ValueError(f"求解集至少需要 {MIN_FIT_VIEWS} 张不同姿态的有效图像，重复与留出图像不计入")
    sources = {r.get("source", "import") for r in records}
    if len(sources) != 1:
        raise ValueError("演示图像、硬件图像和外部导入图像不能混合作为同次标定")
    serials = {r.get("serial") for r in records if r.get("serial")}
    if sources == {'hardware'} and any(not isinstance(r.get('serial'), str) or not r['serial'].strip()
                                       for r in records):
        raise ValueError('每张硬件标定图像都必须保留相机序列号')
    if len(serials) > 1:
        raise ValueError("标定图像来自不同相机")
    objects, images, used, sizes = [], [], [], set()
    held_out, rejected = [], []
    views = TargetViewIndex(columns, rows)
    template = np.zeros((rows * columns, 3), np.float32)
    template[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_mm
    from .image_import import verify_import_identity
    from .camera_window import require_full_window
    for index, record in enumerate(unique.values()):
        checkpoint(cancel_event, on_progress, index, len(unique), '检测标定图像')
        verify_import_identity(record)
        path = Path(record["image_path"])
        payload = path.read_bytes()
        digest = record["image_sha256"]
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("源图像哈希变化，停止标定：" + path.name)
        gray = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("无法读取图像：" + path.name)
        require_full_window(record, (gray.shape[1], gray.shape[0]))
        board = detectors[target_type](gray, columns, rows)
        sizes.add(tuple(board["image_size"]))
        is_holdout = digest in holdout_hashes
        identity = {"path": str(path), "sha256": digest}
        if record.get('capture_metadata') is not None:
            identity['capture_metadata'] = dict(record['capture_metadata'])
        if not board["found"]:
            rejected.append({**identity, "role": "holdout" if is_holdout else "fit", "reason": "target_not_detected"})
            continue
        observed = np.asarray(board["corners"], np.float32).reshape(-1, 1, 2)
        if is_holdout:
            held_out.append((identity, observed))
        else:
            match = views.match_or_add(observed, tuple(board['image_size']), identity)
            if match is not None:
                rejected.append({**identity, 'role': 'fit', 'reason': 'near_duplicate_view',
                                 'matched_image_sha256': match['sha256']})
                continue
            objects.append(template.copy())
            images.append(observed)
            used.append(identity)
    if len(sizes) != 1:
        raise ValueError("图像分辨率不同，不能混合标定")
    if len(used) < MIN_FIT_VIEWS:
        repeated = sum(row['reason'] == 'near_duplicate_view' for row in rejected)
        raise ValueError(f'求解集仅有 {len(used)} 个可计入的靶标视图（近重复 {repeated} 张），'
                         f'需要至少 {MIN_FIT_VIEWS} 个。请查看数据集检查并补充不同倾角、距离和画面位置的图像。')
    checkpoint(cancel_event, on_progress, message='检查求解组的平面几何约束')
    size = next(iter(sizes))
    constraints = planar_constraint_summary([(points, size) for points in images], columns, rows, cancel_event)
    checkpoint(cancel_event, on_progress, message='求解相机模型')
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        objects, images, size, None, None)
    def reprojection_rms(obj, observed, rotation, translation):
        projected, _ = cv2.projectPoints(obj, rotation, translation, matrix, distortion)
        return float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=2))))

    checkpoint(cancel_event, on_progress, message='检查重投影误差')
    errors = [reprojection_rms(*view) for view in zip(objects, images, rotations, translations)]
    held_out_errors = []
    for identity, observed in held_out:
        checkpoint(cancel_event)
        match = views.match_or_add(observed, next(iter(sizes)), identity)
        if match is not None:
            rejected.append({**identity, 'role': 'holdout', 'reason': 'near_duplicate_view',
                             'matched_image_sha256': match['sha256']})
            continue
        found, rotation, translation = cv2.solvePnP(template, observed, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        if not found:
            rejected.append({**identity, "role": "holdout", "reason": "pose_estimation_failed"})
            continue
        held_out_errors.append({**identity, "rms_reprojection_px": reprojection_rms(template, observed, rotation, translation)})
    holdout_rms = float(np.sqrt(np.mean([row["rms_reprojection_px"] ** 2 for row in held_out_errors]))) if held_out_errors else None
    result = {"created_utc": utc_now(), "source": next(iter(sources)),
              "serial": next(iter(serials)) if serials else None,
              "model": "OpenCV pinhole + Brown distortion", "image_size": list(next(iter(sizes))),
              "camera_matrix": matrix.tolist(), "distortion": distortion.ravel().tolist(),
              "rms_reprojection_px": float(rms), "per_image_rms_px": errors,
              "board": {"inner_columns": columns, "inner_rows": rows, "square_mm": square_mm},
              "object_frame": "first inner corner origin; X along columns, Y along rows, Z=X cross Y; mm",
              "pixel_convention": "raw image; zero-based pixel centers",
              "validation": "held-out pose-only reprojection; no independent XYZ validation" if held_out_errors else
                            "fit-only reprojection; no held-out or independent XYZ validation",
              "used_images": used, "rejected_corner_detection": sum(row["reason"] == "target_not_detected" for row in rejected),
              "view_comparison": {"maximum_corner_delta_px": MAX_CORNER_DELTA_PX},
              "planar_constraints": constraints,
              "holdout": {"selected": len(holdout_hashes), "evaluated": len(held_out_errors),
                          "rms_reprojection_px": holdout_rms, "images": held_out_errors},
              "rejected_images": rejected}
    if target_type == 'symmetric_circle_grid':
        result['board'] = {'type': target_type, 'columns': columns, 'rows': rows, 'pitch_mm': square_mm,
                           'center_method': 'blob detection with local ellipse refinement'}
        result['object_frame'] = 'first circle center origin; X along columns, Y along rows, Z=X cross Y; mm'
    destination = (Path(output_root) if output_root else ROOT / "results" / "calibration") / run_id()
    checkpoint(cancel_event, on_progress, message='保存相机内参')
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = destination / "intrinsics.json"
    with TemporaryDirectory(prefix='.intrinsics_', dir=destination.parent) as temp:
        staging = Path(temp)
        (staging / 'intrinsics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                                encoding='utf-8')
        checkpoint(cancel_event)
        staging.rename(destination)
    result["result_path"] = str(path.resolve())
    return result
