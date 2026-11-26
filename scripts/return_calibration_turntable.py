"""Return the mounted calibration target to its recorded optical starting pose."""

import argparse
import hashlib
import json
from pathlib import Path
from threading import Event
import time

import cv2
import numpy as np
import serial

from capture_turntable_calibration_trial import grid_displacement, stationary_frames
from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk
from p100s_factory_timed_trial import COUNTS_PER_MOTOR_TURN, load_verified_trial, run_verified_trial
from p100s_internal_speed import InternalDrive
from p100s_jog import Journal
from scanner_app.core import ROOT, run_id, utc_now
from scanner_app.target_views import grid_orientations


def read_anchor(frame):
    path = Path(frame["image"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != frame["image_sha256"]:
        raise ValueError(f"Anchor image hash differs: {path}")
    return np.asarray(frame["corners_px"], dtype=np.float64).reshape(8, 11, 2)


def board_pose(grid, intrinsics):
    target = np.zeros((88, 3), dtype=np.float64)
    target[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * 10
    matrix = np.asarray(intrinsics["camera_matrix"])
    distortion = np.asarray(intrinsics["distortion"])
    ok, rvec, tvec = cv2.solvePnP(target, grid.reshape(-1, 2), matrix, distortion)
    if not ok or tvec[2, 0] <= 0:
        raise ValueError("Could not determine the board pose")
    return cv2.Rodrigues(rvec)[0]


def return_to_anchor(camera, identity, drive, journal, profile, directory, report, trial, capture, intrinsics):
    initial = read_anchor(trial["groups"]["before"][0])
    last_station = capture["stations"][-1]
    last_grid = read_anchor(capture["groups"][last_station["name"]][0])
    allowed_counts = trial["motion"]["settled_net_encoder_counts"] + last_station["cumulative_motor_encoder_counts"]
    initial_pose = board_pose(initial, intrinsics)

    def measure(grid):
        aligned = min(grid_orientations(grid), key=lambda points: np.sum((points - initial) ** 2))
        rotation = board_pose(aligned, intrinsics)
        return np.rad2deg(cv2.Rodrigues(rotation @ initial_pose.T)[0].ravel())

    grid = stationary_frames(camera, identity, drive, journal, directory, "start", report)
    report["start_station_match"] = grid_displacement(last_grid, grid)
    if report["start_station_match"]["max_px"] > .5:
        raise RuntimeError("Live checkerboard does not match the last recorded station")
    vector = measure(grid)
    angle = float(np.linalg.norm(vector))
    axis = vector / angle if angle > .1 else np.array([0, 1, 0])
    report["travel_plan"] = {"optical_angle_tolerance_deg": .1, "corner_rms_tolerance_px": .5,
                             "outbound_motor_encoder_counts": allowed_counts,
                             "max_reference_seconds_per_step": 4, "max_steps": 14}
    travelled = 0
    for index in range(15):
        optical = grid_displacement(initial, grid)
        report["final_optical"] = {"signed_rotation_deg": angle, **optical}
        if abs(angle) <= .1 and optical["rms_px"] <= .5:
            report["status"] = "initial_pose_verified"
            return
        if angle < 0 or index == 14:
            raise RuntimeError("Optical target crossed or step budget exhausted")
        remaining = allowed_counts - travelled
        # At the 120 rpm stop threshold the commanded interval covers at most
        # two motor turns per second. Reserve another half turn for stopping.
        envelope_seconds = (remaining / COUNTS_PER_MOTOR_TURN - .5) / 2
        seconds = min(4.0, max(.22, (angle - .07) / 3.6), envelope_seconds)
        # The measured reverse acceptance lost about .14 s between command
        # start and steady travel. Near the target compensate for this ramp.
        if angle < 1.0:
            seconds = min(envelope_seconds, max(.2, angle / 3.0 + .13))
        if seconds < .18:
            raise RuntimeError("Optical target is outside the remaining measured return travel")
        motion = run_verified_trial(drive, journal, profile, direction=-1, seconds=seconds, cancel_event=Event())
        row = {"step": index + 1, "seconds": seconds, "motion": motion}
        report["steps"].append(row)
        if (motion["status"] not in ("motor_motion_and_stop_verified", "stop_verified_but_no_motion_observed")
                or not motion.get("cleanup_stop", {}).get("confirmed") or not motion.get("restored_parameters")):
            raise RuntimeError(motion.get("cleanup_error") or motion.get("error") or motion["status"])
        delta = motion["settled_net_encoder_counts"]
        if delta >= 0 or travelled - delta > allowed_counts:
            raise RuntimeError("Reverse displacement is invalid or exceeds the outbound travel")
        travelled -= delta
        row["returned_motor_encoder_counts"] = travelled
        time.sleep(.6)
        grid = stationary_frames(camera, identity, drive, journal, directory, f"step_{index + 1:02d}", report)
        vector = measure(grid)
        signed_angle = float(vector @ axis)
        row["optical"] = {"signed_rotation_deg": signed_angle, **grid_displacement(initial, grid)}
        print(f"Step {index + 1}: {signed_angle:+.3f} deg remaining, corner RMS {row['optical']['rms_px']:.3f} px",
              flush=True)
        if signed_angle >= angle - .015 or np.linalg.norm(vector - signed_angle * axis) > .6:
            raise RuntimeError("Checkerboard did not follow the observed rotary path toward its initial pose")
        angle = signed_angle


def move_to_negative_view(camera, identity, drive, journal, profile, directory, report, capture, intrinsics):
    """Approach a useful negative-facing board pose through stopped optical measurements."""
    last = capture["stations"][-1]
    reference = read_anchor(capture["groups"][last["name"]][0])
    grid = stationary_frames(camera, identity, drive, journal, directory, "start", report)
    report["start_station_match"] = grid_displacement(reference, grid)
    if report["start_station_match"]["max_px"] > .5:
        raise RuntimeError("Live checkerboard differs from the last recorded station")
    report["target"] = {"board_normal_yaw_range_deg": [-35, -25],
                        "maximum_steps": 24, "maximum_motor_turns": 160}
    previous = None
    travelled = 0
    for index in range(25):
        rotation = board_pose(grid, intrinsics)
        normal = rotation[:, 2]
        if normal[2] < 0:
            normal = -normal
        yaw = float(np.rad2deg(np.arctan2(normal[0], normal[2])))
        pitch = float(np.rad2deg(np.arctan2(-normal[1], np.hypot(normal[0], normal[2]))))
        report["final_optical"] = {"board_normal_yaw_deg": yaw, "board_normal_pitch_deg": pitch}
        print(f"Stopped view {index}: board yaw {yaw:+.2f} deg, pitch {pitch:+.2f} deg", flush=True)
        if previous is not None and not .05 < previous - yaw < 20:
            raise RuntimeError("Observed board orientation did not follow the expected reverse direction")
        if -35 <= yaw <= -25:
            report["status"] = "negative_board_view_verified"
            return
        if yaw < -35 or index == 24:
            raise RuntimeError("Target range crossed or bounded move sequence exhausted")
        seconds = 4.0 if yaw > -10 else 2.0
        # Reserve each segment's full nine-turn envelope before issuing it.
        if travelled + 9 * COUNTS_PER_MOTOR_TURN > 160 * COUNTS_PER_MOTOR_TURN:
            raise RuntimeError("Total motor travel envelope exhausted")
        motion = run_verified_trial(drive, journal, profile, direction=-1, seconds=seconds,
                                    cancel_event=Event())
        row = {"step": index + 1, "seconds": seconds, "motion": motion}
        report["steps"].append(row)
        if (motion["status"] != "motor_motion_and_stop_verified"
                or not motion.get("cleanup_stop", {}).get("confirmed")
                or not motion.get("restored_parameters")):
            raise RuntimeError(motion.get("cleanup_error") or motion.get("error") or motion["status"])
        delta = motion["settled_net_encoder_counts"]
        if delta >= 0:
            raise RuntimeError("Reverse motor displacement has unexpected sign")
        travelled -= delta
        row["returned_motor_encoder_counts"] = travelled
        time.sleep(.6)
        previous = yaw
        grid = stationary_frames(camera, identity, drive, journal, directory,
                                 f"step_{index + 1:02d}", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--site-confirmation", required=True)
    parser.add_argument("--negative-view", action="store_true",
                        help="Move to a camera-observed board yaw in -35 to -25 degrees")
    args = parser.parse_args()
    if not args.site_confirmation.strip():
        parser.error("Current return path and stop confirmation is required")
    sources = {}
    data = []
    for name in ("trial", "capture", "intrinsics"):
        path = getattr(args, name).resolve()
        payload = path.read_bytes()
        sources[name] = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}
        data.append(json.loads(payload))
    trial, capture, intrinsics = data
    if (trial["status"] != "stop_capture_verified" or capture["status"] != "station_capture_complete"
            or trial["camera"]["serial"] != capture["camera"]["serial"]
            or capture["camera"]["serial"] != intrinsics["serial"]):
        raise ValueError("Inputs do not describe the verified start and end of one camera calibration")
    key = run_id()
    directory = ROOT / "captures" / "turntable_calibration_trial" / key
    suffix = "negative_board_view" if args.negative_view else "return_initial"
    output = ROOT / "results" / "calibration" / f"{key}_{suffix}"
    directory.mkdir(parents=True)
    output.mkdir(parents=True)
    report_path = output / "report.json"
    print(report_path, flush=True)
    report = {"status": "started", "started_utc": utc_now(), "groups": {}, "steps": [],
              "site_confirmation": args.site_confirmation, "sources": sources,
              "laser_state": capture["laser_state"], "serial_journal": str(output / "serial.jsonl")}
    journal = Journal(Path(report["serial_journal"]))
    camera = None
    finalize = None
    try:
        profile = load_verified_trial(ROOT / "configs" / "turntable_motion_guard.json")
        sdk = load_sdk(DEFAULT_IMPORT)
        initialize = getattr(sdk.MvCamera, "MV_CC_Initialize", None)
        if initialize:
            check(initialize(), "Initialize")
            finalize = getattr(sdk.MvCamera, "MV_CC_Finalize", None)
        devices, descriptions = enumerate_devices(sdk, "gige")
        matches = [item for item in descriptions if item["serial"] == intrinsics["serial"]]
        if len(matches) != 1:
            raise RuntimeError("Could not uniquely identify the calibration camera")
        identity = matches[0]
        camera = TriggerCamera(sdk, devices, identity["index"], 20000, 0)
        with serial.Serial("COM3", 9600, bytesize=8, parity="N", stopbits=2, timeout=.01, write_timeout=.3) as port:
            drive = InternalDrive(port, journal)
            camera.__enter__()
            try:
                window = camera.acquisition_window
                if (not window or window["offset_px"] != [0, 0]
                        or window["size_px"] != intrinsics["image_size"]
                        or (camera.settings["ExposureTime"], camera.settings["Gain"]) != (20000, 0)):
                    raise RuntimeError("Unexpected camera settings for optical return")
                if args.negative_view:
                    move_to_negative_view(camera, identity, drive, journal, profile, directory, report,
                                          capture, intrinsics)
                else:
                    return_to_anchor(camera, identity, drive, journal, profile, directory, report, *data)
            finally:
                check(camera.cam.MV_CC_SetFloatValue("ExposureTime", 8000), "Restore baseline exposure")
                value = sdk.MVCC_FLOATVALUE()
                check(camera.cam.MV_CC_GetFloatValue("ExposureTime", value), "Read restored exposure")
                report["restored_exposure_us"] = float(value.fCurValue)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
    finally:
        if camera:
            report["camera_close_errors"] = camera.close()
        if finalize:
            report["sdk_finalize_code"] = finalize()
        journal.close()
        report["finished_utc"] = utc_now()
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        print(report["status"], report.get("error", ""), report.get("final_optical"), flush=True)
    return 0 if report["status"] in ("initial_pose_verified", "negative_board_view_verified") else 1


if __name__ == "__main__":
    raise SystemExit(main())
