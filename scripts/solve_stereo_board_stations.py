"""Fit both intrinsics and their rigid transform from stopped, paired checkerboards."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scanner_app.core import ROOT, calibrate_intrinsics, run_id
from scanner_app.camera_window import require_full_window
from scanner_app.target_views import TargetViewIndex


def read_station(report, label, serial):
    frames = report["groups"][label]
    stability = report["stationary_checks"][label]
    if (len(frames) != 3 or len(stability["corner_displacement"]) != 2 or
            stability["encoder_span_counts"] > 8 or
            max(v["max_px"] for v in stability["corner_displacement"]) > .5):
        raise ValueError(f"Unverified stationary group {label}")
    for frame in frames:
        image = Path(frame["image"])
        meta = json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        size = (meta["width"], meta["height"])
        require_full_window(meta, size)
        if (meta["camera"]["serial"] != serial or meta["laser_state"] != "off_operator_confirmed"
                or meta["pixel_format"] != "Mono8" or digest != meta["image_sha256"] or digest != frame["image_sha256"]):
            raise ValueError(f"Camera, laser state or raw hash mismatch in {image}")
    first = frames[0]
    record = dict(image_path=first["image"], image_sha256=first["image_sha256"],
                  source="hardware", serial=serial, acquisition_window=meta["acquisition_window"])
    return record, np.asarray(first["corners_px"], np.float32).reshape(8, 11, 2), size


def align_upright_views(a, b):
    # Both installed cameras view the printed front with similar image roll.
    # Determine the signs of the printed row and column directions in the views.
    for axis in (0, 1):
        u = np.diff(a, axis=axis).mean(axis=(0, 1))
        v = np.diff(b, axis=axis).mean(axis=(0, 1))
        cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        if not np.isfinite(cosine) or abs(cosine) < .5:
            raise ValueError("Ambiguous checkerboard orientation between cameras")
        if cosine < 0:
            b = np.flip(b, axis)
    return np.ascontiguousarray(b)


def iter_pairs(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "pose.json":
        if (report.get("source", "hardware") != "hardware" or report["status"] != "captured" or report["pattern"] != [11, 8]
                or report["role"] not in ("fit", "holdout")):
            raise ValueError(f"Unexpected static pose in {path}")
        serials = report["serials"]
        views = []
        for serial in serials:
            obs = report["observations"][serial]
            if obs["corner_counts"] != [88, 88] or obs["repeat_max_px"] > .5:
                raise ValueError(f"Unstable or incomplete static pose in {path}")
            for repeat in (0, 1):
                image = path.parent / f"{serial}_{repeat}.png"
                meta = json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
                payload = image.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                size = (meta["width"], meta["height"])
                require_full_window(meta, size)
                if (meta.get("source", "hardware") != "hardware" or digest != meta["image_sha256"] or meta["camera"]["serial"] != serial
                        or meta["pose_id"] != report["pose_id"] or meta["role"] != report["role"]
                        or meta["pixel_format"] != "Mono8"):
                    raise ValueError(f"Static frame metadata mismatch in {image}")
                if repeat == 0:
                    raw = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
                    found, corners = cv2.findChessboardCornersSB(raw, (11, 8), cv2.CALIB_CB_NORMALIZE_IMAGE)
                    if not found:
                        raise ValueError(f"Checkerboard missing in {image}")
                    record = dict(image_path=str(image.resolve()), image_sha256=digest, source="hardware",
                                  serial=serial, acquisition_window=meta["acquisition_window"])
                    views.append((record, corners.reshape(8, 11, 2), size))
        yield serials, report["role"], views
        return
    # Only previously appended, stationary, paired stations are eligible.
    complete = report["status"] == "station_capture_complete"
    if not complete:
        for motion in report.get("motions", []):
            if (not motion.get("restored_parameters") or not motion.get("cleanup_stop", {}).get("confirmed")
                    or (motion["status"] != "motor_motion_and_stop_verified" and
                        (motion["motion_trigger_attempted"] or not motion.get("error", "").startswith("零给定使能偏移")))):
                raise ValueError(f"Motion outcome outside verified station collection in {path}")
        motions = report.get("motions", [])
        error = report.get("error", "")
        zero_abort = bool(motions and not motions[-1]["motion_trigger_attempted"]
                          and error.startswith("零给定使能偏移"))
        # Both cameras must have completed all checks at every appended station.
        # The incomplete group belongs to the subsequent station and is excluded.
        next_label = f"station_{len(report['stations']):02d}"
        missing_board = error in [f"{label}: full 11 by 8 checkerboard not detected"
                                  for label in (next_label, next_label + "_secondary")]
        image_abort = bool(motions and missing_board and all(
            motion["status"] == "motor_motion_and_stop_verified" for motion in motions))
        if report["status"] != "failed" or not (zero_abort or image_abort):
            raise ValueError(f"Unexpected incomplete capture in {path}")
    if report["mode"] != "intrinsics":
        raise ValueError(f"Expected paired intrinsics images in {path}")
    serials = [report[k]["serial"] for k in ("camera", "secondary_camera")]
    for station in report["stations"]:
        label = station["name"]
        pair = report["stereo_stations"][label]
        if pair["encoder_span_counts"] > 8:
            raise ValueError(f"Encoder drifted across {label}")
        yield serials, station["role"], [read_station(report, label, serials[0]),
                                         read_station(report, pair["secondary_group"], serials[1])]


def solve(paths, output, verification_start=None, repeat_prefixes=None):
    datasets = [[], []]
    indices = [TargetViewIndex(11, 8), TargetViewIndex(11, 8)]
    observations = []
    serials = None
    image_size = None
    skipped = []
    prefix_lengths = dict(repeat_prefixes or {})
    if verification_start is not None:
        prefix_lengths[verification_start] = max(1, prefix_lengths.get(verification_start, 0))
    for path in paths:
        for station_index, (current, role, views) in enumerate(iter_pairs(path)):
            if serials is not None and current != serials:
                raise ValueError("Camera identities or their order differ between batches")
            serials = current
            if station_index < prefix_lengths.get(path.resolve(), 0):
                skipped.append(dict(report=str(path.resolve()), station=station_index,
                                    reason="Predeclared repeat of a previously captured pose",
                                    images=[view[0]["image_path"] for view in views]))
                continue
            grids = []
            for i, (record, grid, size) in enumerate(views):
                if image_size is not None and image_size != size:
                    raise ValueError("Mixed image sizes")
                image_size = size
                prior = indices[i].match_or_add(grid, size, record["image_path"])
                if prior:
                    raise ValueError(f"Repeated board pose between {prior} and {record['image_path']}")
                datasets[i].append(record)
                grids.append(grid)
            a, b = grids
            observations.append((role, a.reshape(-1, 2), align_upright_views(a, b).reshape(-1, 2)))
    fit = [v for v in observations if v[0] == "fit"]
    held = [v for v in observations if v[0] == "holdout"]
    if len(fit) < 8 or len(held) < 3:
        raise ValueError(f"Need at least 8 training poses and 3 held out, received {len(fit)} and {len(held)}")
    models = []
    for records in datasets:
        holdout = [r["image_sha256"] for r, pose in zip(records, observations) if pose[0] == "holdout"]
        model = calibrate_intrinsics(records, 11, 8, 10, output, holdout_hashes=holdout)
        if len(model["used_images"]) != len(fit) or model["holdout"]["evaluated"] != len(held):
            raise ValueError("Single-camera and stereo pose sets differ")
        models.append(model)
    ka, kb = [np.asarray(m["camera_matrix"]) for m in models]
    da, db = [np.asarray(m["distortion"]) for m in models]
    board = np.zeros((88, 3), np.float32)
    board[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * 10
    rms, _, _, _, _, rot, trans, _, _ = cv2.stereoCalibrate(
        [board] * len(fit), [v[1] for v in fit], [v[2] for v in fit],
        ka, da, kb, db, image_size, flags=cv2.CALIB_FIX_INTRINSIC)
    holdout_errors = []
    for _, a, b in held:
        ok, r, t = cv2.solvePnP(board, a, ka, da)
        if not ok:
            raise ValueError("Held-out board pose failed")
        rb = cv2.Rodrigues(rot @ cv2.Rodrigues(r)[0])[0]
        projected = cv2.projectPoints(board, rb, rot @ t + trans, kb, db)[0].reshape(-1, 2)
        holdout_errors.append(float(np.sqrt(np.mean(np.sum((projected - b)**2, axis=1)))))
    result = dict(serials=serials, convention="X_secondary_mm = R @ X_primary_mm + t_mm; OpenCV camera axes",
                  R=rot.tolist(), t_mm=trans.ravel().tolist(), baseline_mm=float(np.linalg.norm(trans)),
                  fit_rms_px=rms, fit_count=len(fit), holdout_count=len(held), image_size=image_size,
                  heldout_primary_pose_to_secondary_rms_px=holdout_errors,
                  intrinsics_files=[m["result_path"] for m in models], source_reports=[str(p.resolve()) for p in paths],
                  verification_only_starts=skipped)
    (output / "stereo.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--verification-start", type=Path,
                        help="Report whose initial station was declared a repeat before acquisition")
    parser.add_argument("--repeat-prefix", nargs=2, action="append", default=[], metavar=("REPORT", "COUNT"),
                        help="Omit leading stations designated as repeats before acquisition")
    args = parser.parse_args()
    repeat = args.verification_start.resolve() if args.verification_start else None
    if repeat and (repeat not in [p.resolve() for p in args.reports] or repeat.name != "report.json"):
        parser.error("--verification-start must identify a supplied station report")
    prefixes = {}
    for name, count in args.repeat_prefix:
        path = Path(name).resolve()
        if (path not in [p.resolve() for p in args.reports] or path.name != "report.json"
                or not count.isdecimal() or not 1 <= int(count) <= 11):
            parser.error("--repeat-prefix requires a supplied station report and a count from 1 to 11")
        prefixes[path] = int(count)
    destination = ROOT / "results/calibration" / (run_id() + "_stereo_board")
    destination.mkdir(exist_ok=False)
    try:
        print(json.dumps(solve(args.reports, destination, repeat, prefixes), indent=2))
    except Exception as exc:
        (destination / "failure.json").write_text(json.dumps({"error": str(exc)}), encoding="utf-8")
        raise
