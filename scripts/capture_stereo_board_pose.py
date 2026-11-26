"""Record one stationary checkerboard pose from two serial-selected GigE cameras."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import cv2
import numpy as np

from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk, save_frame


def board_observations(images, pattern):
    points = []
    for im in images:
        ok, corners = cv2.findChessboardCornersSB(im, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        points.append(corners.reshape(-1, 2) if ok else None)
    obs = {"corner_counts": [len(p) if p is not None else 0 for p in points]}
    if all(p is not None for p in points):
        first, last = points
        if np.linalg.norm(first - last[::-1]) < np.linalg.norm(first - last):
            last = last[::-1]
        shift = np.linalg.norm(last - first, axis=1)
        obs.update(repeat_rms_px=float(np.sqrt(np.mean(shift**2))),
                   repeat_max_px=float(shift.max()), centroid_px=first.mean(axis=0).tolist())
    return obs


def capture_pose(serials, exposure_us, pattern, role, out_root):
    pose = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc_") + uuid.uuid4().hex[:8]
    folder = out_root / pose
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(role=role, pose_id=pose, pattern=list(pattern), serials=serials,
                  timing="sequential software triggers A/B/A/B", frames=[])
    try:
        with ExitStack() as stack:
            sdk = load_sdk(DEFAULT_IMPORT)
            if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
                check(sdk.MvCamera.MV_CC_Initialize(), "Initialize")
                stack.callback(lambda: check(sdk.MvCamera.MV_CC_Finalize(), "Finalize"))
            devices, descriptions = enumerate_devices(sdk, "gige")
            by_serial = {}
            for serial in serials:
                matches = [d for d in descriptions if d["serial"] == serial]
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one device for {serial}")
                d = matches[0]
                cam = stack.enter_context(TriggerCamera(sdk, devices, d["index"], exposure_us, 0))
                by_serial[serial] = (cam, d)
            for repeat in range(2):
                for serial, (cam, d) in by_serial.items():
                    pixels, meta = cam.capture()
                    meta.update(camera=d, pose_id=pose, repeat=repeat, role=role)
                    name = f"{serial}_{repeat}.png"
                    save_frame(pixels, meta, folder / name)
                    report["frames"].append(name)
        report["observations"] = {}
        for serial in serials:
            images = [cv2.imread(str(folder / f"{serial}_{i}.png"), cv2.IMREAD_GRAYSCALE) for i in (0, 1)]
            report["observations"][serial] = board_observations(images, pattern)
        report["status"] = "captured"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        (folder / "pose.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(folder, json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serials", nargs=2, required=True)
    parser.add_argument("--pattern", nargs=2, type=int, required=True)
    parser.add_argument("--exposure-us", type=float, required=True)
    parser.add_argument("--role", choices=["fit", "holdout"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.serials[0] == args.serials[1]:
        parser.error("Two distinct serials are required")
    capture_pose(args.serials, args.exposure_us, tuple(args.pattern), args.role, args.output)
