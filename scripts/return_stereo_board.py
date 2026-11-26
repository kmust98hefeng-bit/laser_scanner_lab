"""Reverse the verified outbound path using both cameras' recorded board grids."""
import argparse
from contextlib import ExitStack
import json
import time
from pathlib import Path
from threading import Event

import numpy as np
import serial

from capture_turntable_calibration_trial import grid_displacement, stationary_frames
from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk
from p100s_factory_timed_trial import COUNTS_PER_MOTOR_TURN, load_verified_trial, run_verified_trial
from p100s_internal_speed import InternalDrive, encoder_phase, encoder_phase_delta
from p100s_jog import Journal
from scanner_app.core import ROOT, run_id
from scanner_app.target_views import grid_orientations
from solve_stereo_board_stations import iter_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_report", type=Path)
    parser.add_argument("--site-confirmation", required=True)
    args = parser.parse_args()
    if not args.site_confirmation.strip():
        parser.error("Current clear return path and available independent stop are required")
    source = json.loads(args.station_report.read_text(encoding="utf-8"))
    pairs = list(iter_pairs(args.station_report))
    if len(pairs) < 2 or source["direction"] != "forward":
        raise ValueError("Need recorded forward travel from the same board installation")
    counts = source["stations"][-1]["cumulative_motor_encoder_counts"]
    verified_counts = sum(m["settled_net_encoder_counts"] for m in source["motions"]
                          if m["status"] == "motor_motion_and_stop_verified")
    if counts != verified_counts or counts <= 0:
        raise ValueError("Outbound encoder budget differs from verified travel")
    ids = pairs[0][0]
    initial = [v[1] for v in pairs[0][2]]
    end = [v[1] for v in pairs[-1][2]]
    key = run_id()
    directory = ROOT / "captures/turntable_calibration_trial" / key
    output = ROOT / "results/calibration" / (key + "_stereo_return")
    directory.mkdir(parents=True)
    output.mkdir(parents=True)
    report = dict(status="started", groups={}, steps=[], observations=[], source=str(args.station_report.resolve()),
                  site_confirmation=args.site_confirmation, laser_state=source["laser_state"],
                  outbound_motor_counts=counts, camera_serials=ids)
    journal = Journal(output / "serial.jsonl")
    print(output, flush=True)
    try:
        profile = load_verified_trial(ROOT / "configs/turntable_motion_guard.json")
        with ExitStack() as stack:
            sdk = load_sdk(DEFAULT_IMPORT)
            if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
                check(sdk.MvCamera.MV_CC_Initialize(), "Initialize")
                stack.callback(lambda: check(sdk.MvCamera.MV_CC_Finalize(), "Finalize"))
            devices, seen = enumerate_devices(sdk, "gige")
            cameras = []
            for sn in ids:
                identity, = [d for d in seen if d["serial"] == sn]
                camera = stack.enter_context(TriggerCamera(sdk, devices, identity["index"], 20000, 0))
                window = camera.acquisition_window
                if (not window or window["offset_px"] != [0, 0] or window["size_px"] != window["max_size_px"]
                        or tuple(window["size_px"]) != pairs[0][2][len(cameras)][2]):
                    raise ValueError("Unexpected camera acquisition window")
                cameras.append((camera, identity))
            port = stack.enter_context(serial.Serial("COM3", 9600, bytesize=8, parity="N", stopbits=2,
                                                     timeout=.01, write_timeout=.3))
            drive = InternalDrive(port, journal)
            previous = None
            remaining = counts
            last_motion = source["motions"][-1]
            last_phase = encoder_phase(last_motion["cleanup_stop"]["samples"][-1]["encoder_words"])
            for index in range(15):
                distances = []
                for i, (camera, identity) in enumerate(cameras):
                    label = f"step_{index:02d}_{ids[i]}"
                    grid = stationary_frames(camera, identity, drive, journal, directory, label, report)
                    if index == 0 and grid_displacement(end[i], grid)["max_px"] > .5:
                        raise RuntimeError("Live board differs from last station; return stopped")
                    aligned = min(grid_orientations(grid), key=lambda g: np.linalg.norm(g - initial[i]))
                    outbound = min(grid_orientations(end[i]), key=lambda g: np.linalg.norm(g - initial[i])) - initial[i]
                    error = aligned - initial[i]
                    fraction = float(np.sum(error * outbound) / np.sum(outbound**2))
                    distances.append(dict(serial=ids[i], rms_px=float(np.sqrt(np.mean(np.sum(error**2, axis=2)))),
                                          signed_fraction=fraction))
                report["observations"].append(distances)
                print("Stopped board observation", index, distances, flush=True)
                phase = encoder_phase(drive.monitor()["encoder_words"])
                if abs(encoder_phase_delta(last_phase, phase)) > 8:
                    raise RuntimeError("Motor phase changed between verified stop and optical check")
                if max(v["rms_px"] for v in distances) <= .5:
                    report["status"] = "initial_pose_verified"
                    break
                fraction = min(v["signed_fraction"] for v in distances)
                if (fraction <= 0 or index == 14 or (previous is not None and
                        any(d["rms_px"] >= p["rms_px"] for d, p in zip(distances, previous)))):
                    raise RuntimeError("Reached optical path limit or failed to approach in both views")
                # Same 120-rpm time envelope and half-turn stopping reserve as the original return.
                envelope = (remaining / COUNTS_PER_MOTOR_TURN - .5) / 2
                seconds = min(2., envelope, counts * fraction / (100 / 60 * COUNTS_PER_MOTOR_TURN))
                if seconds < .18:
                    raise RuntimeError("Remaining verified travel cannot cover a bounded return step")
                motion = run_verified_trial(drive, journal, profile, direction=-1, seconds=seconds, cancel_event=Event())
                report["steps"].append(dict(seconds=seconds, motion=motion))
                if (motion["status"] not in ("motor_motion_and_stop_verified", "stop_verified_but_no_motion_observed")
                        or not motion.get("cleanup_stop", {}).get("confirmed") or not motion.get("restored_parameters")):
                    raise RuntimeError(motion.get("error") or motion["status"])
                delta = motion["settled_net_encoder_counts"]
                if not 0 < -delta <= remaining:
                    raise RuntimeError("Reverse displacement outside recorded outbound travel")
                remaining += delta
                report["remaining_motor_counts"] = remaining
                last_phase = encoder_phase(motion["cleanup_stop"]["samples"][-1]["encoder_words"])
                previous = distances
                time.sleep(.6)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="stopped", error=str(exc) or type(exc).__name__)
    finally:
        journal.close()
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(report["status"], report.get("error", ""), flush=True)
    return int(report["status"] != "initial_pose_verified")


if __name__ == "__main__":
    raise SystemExit(main())
