"""Solve camera intrinsics and two continuous laser planes from stopped stations."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_hikrobot_intrinsics import score_holdout
from scanner_app.core import calibrate_intrinsics, detect_board, run_id, utc_now
from scanner_app.laser_calibration import _error_statistics, _fit_plane, _require_distinct_poses
from scanner_app.reconstruction import intersect_camera_rays


def frames_from_report(path, mode, allow_verified_partial=False, camera_serial=None):
    report = json.loads(path.read_text(encoding="utf-8"))
    image_failure = (report.get('error', '').endswith(('checkerboard was not stationary in the images',
                                                     'full 11 by 8 checkerboard not detected'))
                     or report.get('error', '').startswith('Missing isolated stripe proposal for '))
    verified_partial = (allow_verified_partial and report['status'] == 'failed'
                        and image_failure
                        and bool(report.get('motions'))
                        and all(m.get('status') == 'motor_motion_and_stop_verified'
                                and m.get('cleanup_stop', {}).get('confirmed')
                                and m.get('restored_parameters') for m in report['motions']))
    if report["mode"] != mode or (report["status"] != "station_capture_complete" and not verified_partial):
        raise ValueError("Expected a completed station acquisition for " + mode)
    secondary = camera_serial is not None and camera_serial != report["camera"]["serial"]
    identity = report.get("secondary_camera") if secondary else report["camera"]
    if not identity or (camera_serial and camera_serial != identity["serial"]):
        raise ValueError("Requested camera absent from station report")
    for station in report["stations"]:
        if report.get("laser_round_trip") and station["role"] == "reference":
            continue
        label = station["name"]
        if secondary:
            pair = report["stereo_stations"][label]
            if pair["encoder_span_counts"] > 8:
                raise ValueError("Encoder drifted between cameras")
            label = pair["secondary_group"]
        stability = report['stationary_checks'][label]
        if (stability['encoder_span_counts'] > 8 or
                any(s['max_px'] > .5 for s in stability['corner_displacement'])):
            raise ValueError('Accepted station lacks verified stability')
        frame = report["groups"][label][0]
        image = Path(frame["image"]).resolve()
        content = image.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        metadata = json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
        if (digest != frame["image_sha256"] or digest != metadata["image_sha256"]
                or metadata["laser_state"] != report["laser_state"]
                or metadata["camera"]["serial"] != identity["serial"]):
            raise ValueError("Station image and acquisition metadata disagree: " + str(image))
        yield {"image_path": str(image), "image_sha256": digest, "source": "hardware",
               "serial": metadata["camera"]["serial"], "acquisition_window": metadata["acquisition_window"],
               "role": station["role"], "stripe_masked_board": report.get("stripe_masked_board", False)}, content


def solve_intrinsics(paths, output):
    frames = [frame for path in paths for frame, _ in frames_from_report(path, "intrinsics")]
    holdout = [frame for frame in frames if frame["role"] == "holdout"]
    result = calibrate_intrinsics(frames, 11, 8, 10, output_root=output,
                                  holdout_hashes=[frame["image_sha256"] for frame in holdout])
    if result["holdout"]["evaluated"] < 3:
        raise ValueError("Fewer than three distinct holdout poses passed the camera checks")
    scores = score_holdout(holdout, result, 11, 8, 10, detect_board)
    return {"intrinsics_path": result["result_path"], "fit_views": len(result["used_images"]),
            "fit_rms_px": result["rms_reprojection_px"], "heldout_features": scores,
            "planar_constraints": result["planar_constraints"]}


def cross_stripes(gray, corners, *, background_kernel=9, diagnostics=None):
    """Use straight line proposals on the board, then measure unsaturated local peaks."""
    hull = cv2.convexHull(corners.astype(np.float32))
    x, y, width, height = cv2.boundingRect(hull)
    local_hull = hull - np.asarray([x, y], np.float32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(local_hull).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    crop = gray[y:y + height, x:x + width]
    if background_kernel < 3 or background_kernel % 2 != 1:
        raise ValueError('Background kernel must be an odd integer of at least three')
    base = cv2.medianBlur(crop, background_kernel)
    response = cv2.subtract(crop, base)
    ridges = np.where((response >= 12) & (mask != 0), 255, 0).astype(np.uint8)
    proposals = cv2.HoughLinesP(ridges, 1, np.pi / 360, threshold=35,
                                 minLineLength=max(45, width // 7), maxLineGap=45)
    original_segments = proposals.reshape(-1, 4).astype(float) if proposals is not None else np.empty((0, 4))
    result = {}
    for label, sign in (("image_slope_positive", 1), ("image_slope_negative", -1)):
        segments = original_segments
        lengths = np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1)
        delta = segments[:, 2:] - segments[:, :2]
        eligible = np.flatnonzero((delta[:, 0] * delta[:, 1] * sign > 0)
                                  & (np.abs(delta[:, 0]) >= lengths * .25)
                                  & (np.abs(delta[:, 1]) >= lengths * .2))
        if not len(eligible) and corners.size == 176:
            # A black square can interrupt the stripe for up to its projected
            # diagonal. Use measured grid spacing, not a fixed pixel gap.
            grid = corners.reshape(8, 11, 2)
            cell = max(float(np.median(np.linalg.norm(np.diff(grid, axis=0), axis=2))),
                       float(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2))))
            fallback = cv2.HoughLinesP(ridges, 1, np.pi / 360, threshold=35,
                                       minLineLength=max(45, width // 7),
                                       maxLineGap=max(45, int(np.ceil(1.5 * cell))))
            if fallback is not None:
                segments = fallback.reshape(-1, 4).astype(float)
                delta = segments[:, 2:] - segments[:, :2]
                lengths = np.linalg.norm(delta, axis=1)
                eligible = np.flatnonzero((delta[:, 0] * delta[:, 1] * sign > 0)
                                          & (np.abs(delta[:, 0]) >= lengths * .25)
                                          & (np.abs(delta[:, 1]) >= lengths * .2))
        if not len(eligible):
            raise ValueError(f"Missing isolated stripe proposal for {label}")
        first, second = segments[eligible[np.argmax(lengths[eligible])]].reshape(2, 2)
        direction = (second - first) / np.linalg.norm(second - first)
        normal = np.array([-direction[1], direction[0]])
        yy, xx = np.where(ridges)
        candidates = np.column_stack((xx, yy)).astype(np.float32)
        band = np.abs((candidates - first) @ normal) <= 8
        vx, vy, px, py = cv2.fitLine(candidates[band], cv2.DIST_HUBER, 0, .01, .01).ravel()
        result[label] = np.array([vx, vy, px, py], dtype=float)
    measured = {}
    offsets = np.arange(-9, 10, dtype=np.float32)
    for label, line in result.items():
        direction, origin = line[:2], line[2:]
        other = next(value for key, value in result.items() if key != label)
        normal = np.array([-direction[1], direction[0]])
        axis = np.arange(-np.hypot(width, height), np.hypot(width, height), 1.5)
        centers = origin + axis[:, None] * direction
        distance_to_other = np.abs((centers - other[2:]) @ np.array([-other[1], other[0]]))
        centers = centers[distance_to_other > 15]
        sample = (centers[:, None, :] + offsets[None, :, None] * normal).astype(np.float32)
        ix, iy = sample[:, :, 0], sample[:, :, 1]
        intensities = cv2.remap(crop.astype(np.float32), ix, iy, cv2.INTER_LINEAR)
        inside = cv2.remap(mask, ix, iy, cv2.INTER_NEAREST).min(axis=1) == 255
        baseline = np.median(intensities[:, [0, 1, 2, -3, -2, -1]], axis=1)
        peaks = intensities.argmax(axis=1)
        peak = intensities[np.arange(len(peaks)), peaks]
        valid = inside & (peak < 254) & (peak - baseline >= 12) & (peaks >= 6) & (peaks <= 12)
        row_indices = np.flatnonzero(valid)
        neighborhood = peaks[valid, None] + np.arange(-2, 3)
        weights = np.maximum(intensities[row_indices[:, None], neighborhood] - baseline[valid, None], 0)
        refined_offsets = np.sum(weights * offsets[neighborhood], axis=1) / weights.sum(axis=1)
        points = centers[valid] + refined_offsets[:, None] * normal
        if len(points) < 30 or np.ptp(points @ direction) < 80:
            raise ValueError(f"Insufficient usable on-board stripe span for {label}")
        measured[label] = points + [x, y]
        if diagnostics is not None:
            diagnostics[label] = dict(peak_offset=offsets[peaks[valid]].copy(),
                                      centroid_offset=refined_offsets.copy(),
                                      section_coordinate=centers[valid] @ direction,
                                      proposal_centers=centers[inside] + [x, y],
                                      section_ids=np.rint((centers[inside] - origin) @ direction / 1.5).astype(int),
                                      selected_in_proposals=valid[inside],
                                      profile_normal=normal.copy())
    return measured


def stereo_board_stripes(gray, corners, *, diagnostics=None):
    options={} if diagnostics is None else {'diagnostics':diagnostics}
    try:
        return cross_stripes(gray, corners, **options)
    except ValueError as exc:
        if not str(exc).startswith("Missing isolated stripe proposal for "):
            raise
    return cross_stripes(gray, corners, background_kernel=21, **options)


def _detect_full_board(gray):
    board = detect_board(gray, 11, 8)
    if not board["found"]:
        found, points = cv2.findChessboardCornersSB(
            gray, (11, 8), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        if found:
            board.update(found=True, corners=points.reshape(-1, 2).tolist(),
                         coverage_pct=float(cv2.contourArea(cv2.convexHull(points)) * 100 / gray.size))
    return board


def detect_stripe_masked_board(gray):
    """Locate the board using narrow stripe masks; measure stripes only on raw Mono8."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    gain = 220 / max(1, np.percentile(gray[::4, ::4], 95))
    coarse = _detect_full_board(cv2.convertScaleAbs(opened, alpha=gain))
    if not coarse["found"]:
        return coarse
    stripes = stereo_board_stripes(gray, np.asarray(coarse["corners"], dtype=np.float32))
    mask = np.zeros_like(gray)
    reach = np.hypot(*gray.shape)
    for pixels in stripes.values():
        vx, vy, x, y = cv2.fitLine(pixels.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        ends = [tuple(np.rint([x + sign * reach * vx, y + sign * reach * vy]).astype(int))
                for sign in (-1, 1)]
        cv2.line(mask, *ends, 255, 33)
    return _detect_full_board(cv2.convertScaleAbs(np.where(mask, opened, gray), alpha=gain))


def laser_free_corners(corners, stripes, exclusion_px):
    """Exclude a fixed band around measured stripe lines, before pose fitting."""
    if not np.isfinite(exclusion_px) or exclusion_px < 0:
        raise ValueError('Invalid laser corner exclusion distance')
    keep = np.ones(len(corners), dtype=bool)
    if exclusion_px == 0:
        return keep
    for pixels in stripes.values():
        vx, vy, x, y = cv2.fitLine(np.asarray(pixels, np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        distances = np.abs((corners - [x, y]) @ np.array([-vy, vx]))
        keep &= distances > exclusion_px
    if np.count_nonzero(keep) < 40:
        raise ValueError('Too few laser-free corners for board pose')
    hull = lambda p: cv2.contourArea(cv2.convexHull(np.asarray(p, np.float32)))
    if hull(corners[keep]) < .6 * hull(corners):
        raise ValueError('Laser-free corners have insufficient spatial coverage')
    return keep


def solve_lasers(paths, intrinsics_path, output, report, *, exclusion_px=0, allow_verified_partial=False):
    intrinsics_bytes = intrinsics_path.read_bytes()
    intrinsics = json.loads(intrinsics_bytes)
    matrix, distortion = np.array(intrinsics["camera_matrix"]), np.array(intrinsics["distortion"])
    object_points = np.zeros((88, 3), dtype=np.float64)
    object_points[:, :2] = np.mgrid[0:11, 0:8].T.reshape(-1, 2) * 10
    measured = {}
    report["stripe_checks"] = checks = []
    for path in paths:
        for frame, content in frames_from_report(path, "laser", allow_verified_partial, intrinsics["serial"]):
            row = dict(frame)
            checks.append(row)
            gray = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
            if (frame["serial"] != intrinsics["serial"] or gray is None or gray.dtype != np.uint8
                    or list(gray.shape[::-1]) != intrinsics["image_size"]):
                raise ValueError("Laser station image does not match the calibrated camera")
            try:
                board = detect_stripe_masked_board(gray) if frame.get("stripe_masked_board") else detect_board(gray, 11, 8)
                if not board["found"]:
                    raise ValueError("Full checkerboard not detected")
                corners = np.asarray(board["corners"], dtype=np.float64)
                extractor = stereo_board_stripes if frame.get("stripe_masked_board") else cross_stripes
                stripes = extractor(gray, corners)
                keep = laser_free_corners(corners, stripes, exclusion_px)
                row['pose_corners_used'] = int(keep.sum())
                row['pose_corners_excluded'] = np.flatnonzero(~keep).tolist()
                ok, rvec, tvec = cv2.solvePnP(object_points[keep], corners[keep], matrix, distortion)
                if not ok:
                    raise ValueError("Board pose estimation failed")
                rotation = cv2.Rodrigues(rvec)[0]
                camera_corners = object_points @ rotation.T + tvec.ravel()
                normal = rotation[:, 2]
                board_plane = np.r_[normal, -normal @ tvec.ravel()]
                row['board_plane_camera'] = board_plane.tolist()
                row["points"] = {}
                for label, pixels in stripes.items():
                    points = intersect_camera_rays(pixels, matrix, distortion, board_plane)
                    if len(points) != len(pixels):
                        raise ValueError("Invalid depth in laser–board intersections")
                    row["points"][label] = len(points)
                    measured.setdefault(label, []).append((points, camera_corners, board_plane, {
                        "off_frame_id": frame["image_sha256"], "role": frame["role"],
                        "image_path": frame["image_path"]}))
            except (ValueError, cv2.error) as exc:
                row["error"] = str(exc)
    if len(measured) != 2:
        raise ValueError("Two stripe identities were not observed")
    planes = {}
    for label, frames in measured.items():
        fit = [points for points, _, _, row in frames if row["role"] == "fit"]
        holdout = [points for points, _, _, row in frames if row["role"] == "holdout"]
        if len(fit) < 3 or len(holdout) < 2:
            raise ValueError(f"{label}: insufficient disjoint board planes ({len(fit)} fit, {len(holdout)} holdout)")
        _require_distinct_poses(frames, 10)
        coefficients, spread = _fit_plane(fit, 10)
        for points, _, _, row in frames:
            row.update(_error_statistics(points @ coefficients[:3] + coefficients[3]))
        plane = {"schema_version": 1, "status": "completed", "source": "hardware",
                 "coordinate_frame": "OpenCV camera frame", "units": "mm",
                 "camera_serial": intrinsics["serial"], "image_size": intrinsics["image_size"],
                 "laser_plane": {"laser_id": label, "coefficients": coefficients.tolist()},
                 "identity_basis": "opposite observed stripe slopes over the captured stations",
                 "pose_corner_exclusion_px": exclusion_px,
                 "stripe_extractor": "local ridge centroid; missing Hough branch retries with measured 1.5-cell gap",
                 "training_transverse_rms_mm": spread,
                 "train": {"pair_count": len(fit), **_error_statistics(np.concatenate(fit) @ coefficients[:3] + coefficients[3])},
                 "holdout": {"pair_count": len(holdout), **_error_statistics(np.concatenate(holdout) @ coefficients[:3] + coefficients[3])},
                 "frames": [row for _, _, _, row in frames],
                 "inputs": {"intrinsics": {"path": str(intrinsics_path),
                                            "sha256": hashlib.sha256(intrinsics_bytes).hexdigest()}}}
        planes[label] = plane
    for label, plane in planes.items():
        path = output / f"laser_plane_{label}.json"
        path.write_text(json.dumps(plane, indent=2, allow_nan=False), encoding="utf-8")
    return planes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("intrinsics", "laser"))
    parser.add_argument("station_reports", metavar="REPORT", nargs="+", type=Path)
    parser.add_argument("--intrinsics", type=Path)
    parser.add_argument("--exclude-laser-corners-px", type=float, default=0)
    parser.add_argument("--accepted-stations-only", action="store_true",
                        help="Also accept completed stations before a verified stationary-image abort")
    args = parser.parse_args()
    if args.mode == "laser" and not args.intrinsics:
        parser.error("laser mode requires --intrinsics")
    paths = [path.resolve() for path in args.station_reports]
    output = paths[0].parent.parent / f"{run_id()}_{args.mode}_solve"
    output.mkdir()
    report = {"status": "started", "mode": args.mode, "started_utc": utc_now(),
              "station_reports": [str(path) for path in paths]}
    try:
        if args.mode == "intrinsics":
            report["result"] = solve_intrinsics(paths, output)
        else:
            report["result"] = solve_lasers(paths, args.intrinsics.resolve(), output, report,
                                           exclusion_px=args.exclude_laser_corners_px,
                                           allow_verified_partial=args.accepted_stations_only)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        report["finished_utc"] = utc_now()
        path = output / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(path, report["status"], report.get("error", ""), flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
