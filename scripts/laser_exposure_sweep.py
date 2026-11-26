"""Record a stationary, always-on laser exposure sweep using the local MVS SDK.

Changes camera RAM settings only. Does not operate laser, stage, lens or lighting.
Raw Mono8 PNGs include settling frames; no processing is applied to saved pixels.
"""
import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np

from hikrobot_capture import (DEFAULT_IMPORT, TriggerCamera, check,
                             enumerate_devices, load_sdk, save_frame)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_node(camera, sdk, key, kind):
    cls, getter, attr = {
        "float": (sdk.MVCC_FLOATVALUE, "MV_CC_GetFloatValue", "fCurValue"),
        "int": (sdk.MVCC_INTVALUE, "MV_CC_GetIntValue", "nCurValue"),
        "enum": (sdk.MVCC_ENUMVALUE, "MV_CC_GetEnumValue", "nCurValue"),
        "bool": (ct.c_bool, "MV_CC_GetBoolValue", "value"),
    }[kind]
    value = cls()
    ret = getattr(camera, getter)(key, value)
    if ret:
        return {"read_error": f"0x{ret & 0xffffffff:08X}"}
    return getattr(value, attr)


def pixel_stats(pixels):
    values = np.frombuffer(pixels, dtype=np.uint8)
    hist = np.bincount(values, minlength=256)
    return {"min_dn": int(values.min()), "max_dn": int(values.max()),
            "mean_dn": float(values.mean()),
            "full_scale_pixels": int(hist[255]),
            "full_scale_fraction": float(hist[255] / values.size),
            "histogram": hist.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--sdk-dir", default=os.environ.get("MVS_IMPORT_DIR", str(DEFAULT_IMPORT)))
    parser.add_argument("--exposures-us", nargs="+", type=float,
                        default=[2000, 1000, 500, 250, 125, 62.5, 31.25, 4000, 8000, 2000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("captures/laser_exposure_sweep"))
    parser.add_argument("--scene-ready", action="store_true",
                        help="Operator confirms stationary board, constant laser supply, lens and illumination")
    args = parser.parse_args()
    if not args.scene_ready:
        parser.error("Confirm the physical scene before using --scene-ready")
    if args.repeats < 1 or any(not math.isfinite(x) or x <= 0 for x in args.exposures_us):
        parser.error("Exposures and repeats must be positive and finite")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc_") + uuid.uuid4().hex[:8]
    folder = args.output / run_id
    folder.mkdir(parents=True, exist_ok=False)
    report = {"run_id": run_id, "started_utc": now(), "status": "started",
              "serial": args.serial, "exposures_us": args.exposures_us,
              "repeats": args.repeats, "gain_db_requested": 0,
              "operator_scene_ready": True, "laser_supply_v": None,
              "aperture_f_number": None, "laser_power_measured_mw": None,
              "physical_conditions": "Operator confirmed fixed scene; not instrument verified",
              "saved_count": 0, "measurement_count": 0,
              "settings_policy": "RAM only; not restored automatically; no UserSet save",
              "analysis_limit": "Global clipping is diagnostic only; board and laser ROIs required for ND inference"}
    rows = []
    sdk = None
    initialized = False
    try:
        sdk = load_sdk(args.sdk_dir)
        if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
            check(sdk.MvCamera.MV_CC_Initialize(), "Initialize")
            initialized = True
        devices, descriptions = enumerate_devices(sdk, "gige")
        report["devices"] = descriptions
        selected = [d for d in descriptions if d["serial"] == args.serial]
        if len(selected) != 1:
            raise RuntimeError("Camera serial not found uniquely")
        with TriggerCamera(sdk, devices, selected[0]["index"], args.exposures_us[0], 0) as camera:
            # Gamma is disabled while stopped if the camera exposes the switch.
            check(camera.cam.MV_CC_StopGrabbing(), "Stop before configuring gamma")
            camera.grabbing = False
            gamma_before = read_node(camera.cam, sdk, "GammaEnable", "bool")
            report["gamma_enable_before"] = gamma_before
            if isinstance(gamma_before, bool):
                check(camera.cam.MV_CC_SetBoolValue("GammaEnable", False), "Disable GammaEnable")
            report["fixed_nodes"] = {
                key: read_node(camera.cam, sdk, key, kind) for key, kind in [
                    ("GammaEnable", "bool"), ("Gamma", "float"),
                    ("ExposureAuto", "enum"), ("GainAuto", "enum"),
                    ("Gain", "float"), ("BlackLevel", "int"),
                    ("BlackLevelEnable", "bool"), ("DigitalShiftEnable", "bool"),
                    ("ContrastRatioEnable", "bool"), ("Width", "int"), ("Height", "int"),
                    ("OffsetX", "int"), ("OffsetY", "int"),
                    ("BinningHorizontal", "enum"), ("BinningVertical", "enum")
                ]}
            report["linear_response_verified"] = False
            report["gamma_disabled_readback"] = report["fixed_nodes"]["GammaEnable"] is False
            check(camera.cam.MV_CC_StartGrabbing(), "StartGrabbing")
            camera.grabbing = True
            with (folder / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
                for step, requested in enumerate(args.exposures_us):
                    check(camera.cam.MV_CC_SetFloatValue("ExposureTime", requested), "Set ExposureTime")
                    actual = sdk.MVCC_FLOATVALUE()
                    check(camera.cam.MV_CC_GetFloatValue("ExposureTime", actual), "Read ExposureTime")
                    if abs(actual.fCurValue - requested) > max(0.1, requested * .01):
                        raise RuntimeError(f"Exposure readback differs: {requested} vs {actual.fCurValue}")
                    camera.settings["ExposureTime"] = actual.fCurValue
                    time.sleep(.2)
                    for repeat in range(args.repeats + 1):
                        role = "settling" if repeat == 0 else "measurement"
                        pixels, meta = camera.capture(max(5000, math.ceil(actual.fCurValue / 1000) + 3000))
                        gain = read_node(camera.cam, sdk, "Gain", "float")
                        exposure = read_node(camera.cam, sdk, "ExposureTime", "float")
                        if not isinstance(gain, (int, float)) or abs(gain) > .01:
                            raise RuntimeError(f"Gain is not fixed at zero: {gain}")
                        if not isinstance(exposure, (int, float)) or abs(exposure - actual.fCurValue) > .1:
                            raise RuntimeError("Exposure changed unexpectedly")
                        meta.update(run_id=run_id, camera=selected[0], step=step, repeat=repeat,
                                    role=role, exposure_requested_us=requested,
                                    exposure_readback_us=exposure, gain_readback_db=gain,
                                    laser_state="on_operator_reported", stage_state="stationary_operator_reported")
                        filename = f"step_{step:02d}_exp_{requested:g}us_rep_{repeat:02d}_{role}.png"
                        save_frame(pixels, meta, folder / filename)
                        stats = pixel_stats(pixels)
                        entry = dict(meta, image_path=filename, stats=stats)
                        manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        manifest.flush()
                        report["saved_count"] += 1
                        report["measurement_count"] += int(role == "measurement")
                        rows.append({"image_path": filename, "step": step, "role": role,
                                     "exposure_us": exposure, "frame_number": meta["frame_number"],
                                     **{k: v for k, v in stats.items() if k != "histogram"}})
                        print(f"Saved {filename}: max={stats['max_dn']}, full_scale={stats['full_scale_pixels']}", flush=True)
                        time.sleep(.15)
        report["status"] = "capture_completed"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            if initialized:
                check(sdk.MvCamera.MV_CC_Finalize(), "Finalize")
        except Exception as exc:
            report.update(status="failed", finalize_error=str(exc))
            raise
        finally:
            report["finished_utc"] = now()
            with (folder / "session.json").open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
            if rows:
                with (folder / "global_statistics.csv").open("x", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            print(folder.resolve(), flush=True)


if __name__ == "__main__":
    main()
