"""Capture a checkerboard before and after one supervised factory-profile move."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from threading import Event

import numpy as np
import cv2
import serial

from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk, save_frame
from p100s_factory_timed_trial import (COUNTS_PER_MOTOR_TURN, _encoder_span, _require_idle,
                                       load_verified_trial, run_verified_trial)
from p100s_internal_speed import FACTORY_STILL_SPAN_COUNTS, InternalDrive, encoder_phase, encoder_phase_delta
from p100s_jog import Journal, check_cancel
from scanner_app.core import ROOT, detect_board, run_id, utc_now
from scanner_app.target_views import grid_orientations, TargetViewIndex


def grid_displacement(first, second):
    distances = min((np.linalg.norm(first - order, axis=2) for order in grid_orientations(second)),
                    key=lambda values: np.mean(values ** 2))
    return {"rms_px": float(np.sqrt(np.mean(distances ** 2))), "max_px": float(distances.max())}


def laser_stationary_displacements(grids, stripe_sets):
    """Measure motion on the same spatially distributed laser-free corners."""
    from solve_turntable_calibration import laser_free_corners
    aligned = [grids[0]] + [min(grid_orientations(g), key=lambda order:
                                 np.mean((grids[0] - order) ** 2)) for g in grids[1:]]
    masks = [laser_free_corners(g.reshape(-1, 2), stripes, 12)
             for g, stripes in zip(aligned, stripe_sets)]
    keep = np.logical_and.reduce(masks)
    if len(grids) != 3 or len(stripe_sets) != 3 or int(keep.sum()) < 60:
        raise RuntimeError('Insufficient common laser-free corners for stationary verification')
    for grid in aligned:
        points = grid.reshape(-1, 2).astype(np.float32)
        if cv2.contourArea(cv2.convexHull(points[keep])) < .8 * cv2.contourArea(cv2.convexHull(points)):
            raise RuntimeError('Common laser-free corners do not cover enough of the board')
    shifts = []
    for grid in aligned[1:]:
        distances = np.linalg.norm((grid - aligned[0]).reshape(-1, 2)[keep], axis=1)
        shifts.append({'rms_px': float(np.sqrt(np.mean(distances**2))), 'max_px': float(distances.max())})
    return shifts, np.flatnonzero(keep).tolist()


class FileCancelEvent:
    """Event-compatible cancellation; never interrupts the drive cleanup path."""

    def __init__(self, path=None, external_event=None):
        self.path = Path(path) if path is not None else None
        self.event = Event()
        self.external_event = external_event

    def set(self):
        self.event.set()

    def is_set(self):
        if self.event.is_set() or (self.external_event is not None and self.external_event.is_set()):
            return True
        try:
            requested = self.path is not None and self.path.exists()
        except OSError:
            requested = True  # Losing the cancellation channel fails closed.
        if requested:
            self.event.set()
        return self.event.is_set()


def require_motion_completed(motion):
    """Cancellation is successful only after the existing primitive cleans up."""
    if motion['status'] == 'motor_motion_and_stop_verified':
        return
    if (motion['status'] == 'cancelled_and_stop_verified'
            and motion.get('cleanup_stop', {}).get('confirmed')
            and motion.get('restored_parameters')):
        raise InterruptedError('Acquisition cancelled after verified motor stop and restoration')
    raise RuntimeError(motion.get('cleanup_error') or motion.get('error') or motion['status'])


def axis_return_limits(path, report):
    payload = Path(path).read_bytes()
    prior = json.loads(payload)
    moves = prior["motions"]
    if (prior["mode"] != "axis" or prior["direction"] != "reverse"
            or prior["status"] != "station_capture_complete" or not moves
            or len(prior["stations"]) != len(moves) + 1
            or prior["laser_state"] != report["laser_state"]
            or any(prior[k]["serial"] != report[k]["serial"] for k in ("camera", "secondary_camera"))):
        raise ValueError("Expected a complete reverse axis run from this stereo setup")
    for m in moves:
        if (m["status"] != "motor_motion_and_stop_verified" or not m["cleanup_stop"]["confirmed"]
                or not m["restored_parameters"] or m["original_parameters"] != m["restored_parameters"]
                or not 0 < -m["settled_net_encoder_counts"] <= 4 * COUNTS_PER_MOTOR_TURN):
            raise ValueError("Unverified outbound motion")
    budget = -sum(m["settled_net_encoder_counts"] for m in moves)
    end = prior["stations"][-1]
    if budget != -end["cumulative_motor_encoder_counts"]:
        raise ValueError("Reverse encoder budget mismatch")
    label = end["name"]
    grids = []
    for group in (label, prior["stereo_stations"][label]["secondary_group"]):
        frame = prior["groups"][group][0]
        if hashlib.sha256(Path(frame["image"]).read_bytes()).hexdigest() != frame["image_sha256"]:
            raise ValueError("Reverse endpoint image hash mismatch")
        grids.append(np.asarray(frame["corners_px"]).reshape(8,11,2))
    report.update(outbound_sha256=hashlib.sha256(payload).hexdigest(), outbound_counts=budget)
    return budget, encoder_phase(moves[-1]["final_stopped"][-1]["encoder_words"]), grids


def checked_axis_pause(prior, outbound_path, zero_path):
    """Join the aborted enable and subsequent zero-only check to the last completed station."""
    if (prior["axis_return_from"] != str(outbound_path.resolve())
            or hashlib.sha256(outbound_path.read_bytes()).hexdigest() != prior["outbound_sha256"]
            or prior["time_at_reference_s"] != 1.55):
        raise ValueError("Inconsistent bounded return source")
    done = prior["motions"][:-1]
    if (not done or len(done)+1 != len(prior["stations"])
            or any(m["status"] != "motor_motion_and_stop_verified"
                   or m["requested_motor_rpm"] != 100 or not m["cleanup_stop"]["confirmed"]
                   or m["restored_parameters"] != m["original_parameters"]
                   or not 0 < m["settled_net_encoder_counts"] <= 4*COUNTS_PER_MOTOR_TURN for m in done)
            or sum(m["settled_net_encoder_counts"] for m in done) != prior["stations"][-1]["cumulative_motor_encoder_counts"]):
        raise ValueError("Unverified completed forward travel")
    data = zero_path.read_bytes()
    record = json.loads(data)
    zero = record["trial"]
    if (record["status"] != "zero_reference_enable_and_stop_verified" or record.get("error")
            or record["camera_errors"] or zero["status"] != record["status"]
            or zero["requested_motor_rpm"] != 0 or zero["motion_trigger_attempted"]
            or zero["zero_enable_offset_limit_counts"] != 32
            or len(zero["zero_reference_encoder_offsets"]) < 5
            or max(map(abs,zero["zero_reference_encoder_offsets"])) > 32):
        raise ValueError("Expected the successful standard zero-only check")
    phase = encoder_phase(done[-1]["final_stopped"][-1]["encoder_words"])
    reserve = 0
    for step in (prior["motions"][-1], zero):
        if (not step["cleanup_stop"]["confirmed"] or not step["restored_parameters"]
                or step["restored_parameters"] != step["original_parameters"]):
            raise ValueError("Unverified restoration after zero enable")
        baseline = encoder_phase(step["baseline_samples"][0]["encoder_words"])
        gap = abs(encoder_phase_delta(phase, baseline))
        if gap > FACTORY_STILL_SPAN_COUNTS:
            raise ValueError("Discontinuous feedback between stationary checks")
        phase = encoder_phase(step["final_stopped"][-1]["encoder_words"])
        reserve += gap + abs(encoder_phase_delta(baseline, phase)) + FACTORY_STILL_SPAN_COUNTS
    return dict(zero_report=str(zero_path.resolve()), zero_sha256=hashlib.sha256(data).hexdigest(),
                phase=phase, reserve_counts=reserve)


def stationary_frames(camera, identity, drive, journal, directory, label, report, cancel_event=None):
    samples = []
    records = report["groups"][label] = []
    grids = []
    stripe_sets = []
    for index in range(3):
        check_cancel(cancel_event)
        before = drive.monitor()
        _require_idle(before)
        samples.append(before)
        pixels, metadata = camera.capture(timeout_ms=2500)
        after = drive.monitor()
        samples.append(after)
        path = directory / f"{label}_{index:02d}.png"
        metadata.update(camera=identity, motor_feedback_before=before, motor_feedback_after=after,
                        laser_state=report["laser_state"], table_angle_deg=None)
        save_frame(pixels, metadata, path)
        journal.event("stationary_frame", path=path.name, before=before, after=after,
                      trigger_sent_utc=metadata["trigger_sent_utc"])
        record = {"image": str(path), "image_sha256": metadata["image_sha256"]}
        records.append(record)
        _require_idle(after)
        if _encoder_span(samples) > FACTORY_STILL_SPAN_COUNTS:
            raise RuntimeError(f"{label}: motor encoder changed during stationary captures")
        check_cancel(cancel_event)
        gray = np.frombuffer(pixels, np.uint8).reshape(metadata["height"], metadata["width"])
        if report.get("stripe_masked_board"):
            from solve_turntable_calibration import detect_stripe_masked_board
            board = detect_stripe_masked_board(gray)
        else:
            board = detect_board(gray, 11, 8)
        record.update(board_found=board["found"], coverage_pct=board["coverage_pct"])
        if not board["found"]:
            raise RuntimeError(f"{label}: full 11 by 8 checkerboard not detected")
        grid = np.asarray(board["corners"]).reshape(8, 11, 2)
        record["corners_px"] = grid.reshape(-1, 2).tolist()
        grids.append(grid)
        if report.get('laser_aware_stability'):
            from solve_turntable_calibration import cross_stripes, stereo_board_stripes
            extractor = stereo_board_stripes if report.get("stripe_masked_board") else cross_stripes
            stripe_sets.append(extractor(gray, grid.reshape(-1, 2)))
    shifts = [grid_displacement(grids[0], grid) for grid in grids[1:]]
    stationary = report.setdefault("stationary_checks", {})[label] = {
        "corner_displacement": shifts, "encoder_span_counts": _encoder_span(samples),
        "motor_samples": samples}
    if report.get('laser_aware_stability'):
        stationary['all_corner_displacement'] = shifts
        shifts, kept = laser_stationary_displacements(grids, stripe_sets)
        stationary.update(corner_displacement=shifts, common_corner_indices=kept,
                          laser_exclusion_px=12, minimum_common_corners=60, minimum_hull_fraction=.8)
    if any(shift["max_px"] > 0.5 for shift in shifts):
        raise RuntimeError(f"{label}: checkerboard was not stationary in the images")
    return grids[0]


def collect_stations(camera, identity, drive, journal, profile, directory, report, mode, observe_forward_zero=False,
                     cancel_event=None, on_progress=None, secondary=None):
    cancel_event = cancel_event if cancel_event is not None else Event()
    check_cancel(cancel_event)
    motions, stations = report["motions"], report["stations"]
    direction = 1 if report["direction"] == "forward" else -1
    acceptance = report["acceptance"]
    total_counts = stations[-1]["cumulative_motor_encoder_counts"] if stations else 0
    returning = report.get("axis_return_from")
    if returning:
        budget, last_phase, endpoint = axis_return_limits(returning, report)
        if report.get("axis_pause"):
            last_phase = report["axis_pause"]["phase"]
            budget -= report["axis_pause"]["reserve_counts"]
    previous = None
    distinct_views = TargetViewIndex(11, 8)
    for station in stations:
        frame = report["groups"][station["name"]][0]
        distinct_views.match_or_add(frame["corners_px"], tuple(camera.acquisition_window["size_px"]),
                                    station["name"])
    if stations:
        last_frame = report["groups"][stations[-1]["name"]][0]
        previous = np.asarray(last_frame["corners_px"]).reshape(8, 11, 2)
        resumed_grid = stationary_frames(camera, identity, drive, journal, directory, "resume_check", report, cancel_event)
        shift = report["resume_displacement"] = grid_displacement(previous, resumed_grid)
        if shift["max_px"] > acceptance["max_stationary_corner_shift_px"]:
            raise RuntimeError("Checkerboard shifted after the interrupted station")
        if secondary is not None:
            other_camera, other_identity = secondary
            prior_label = report["stereo_stations"][stations[-1]["name"]]["secondary_group"]
            prior_grid = np.asarray(report["groups"][prior_label][0]["corners_px"]).reshape(8, 11, 2)
            current = stationary_frames(other_camera, other_identity, drive, journal, directory,
                                        "resume_secondary", report, cancel_event)
            shift = report["secondary_resume_displacement"] = grid_displacement(prior_grid, current)
            if shift["max_px"] > acceptance["max_stationary_corner_shift_px"]:
                raise RuntimeError("Secondary camera board shifted after the interrupted station")
            if returning:
                samples = [s for g in ("resume_check","resume_secondary")
                           for s in report["stationary_checks"][g]["motor_samples"]]
                if _encoder_span(samples) > FACTORY_STILL_SPAN_COUNTS:
                    raise RuntimeError("Motor changed during stereo resume check")
    if observe_forward_zero:
        diagnostic = report["forward_zero_observation"] = run_verified_trial(
            drive, journal, profile, direction=1, seconds=.1, cancel_event=cancel_event,
            check_only=True, observe_forward_zero=True)
        print(json.dumps({"forward_zero_observation": diagnostic["status"],
                          "offsets": diagnostic["zero_reference_encoder_offsets"],
                          "stopped_offset": diagnostic.get("zero_reference_stopped_offset")}), flush=True)
        if diagnostic["status"] != "zero_reference_enable_and_stop_verified":
            raise RuntimeError(diagnostic.get("cleanup_error") or diagnostic.get("error") or diagnostic["status"])
        time.sleep(acceptance["post_restore_settle_s"])
        verified_grid = stationary_frames(camera, identity, drive, journal, directory, "after_zero_observation", report, cancel_event)
        shift = report["post_observation_displacement"] = grid_displacement(previous, verified_grid)
        if shift["max_px"] > acceptance["max_stationary_corner_shift_px"]:
            raise RuntimeError("Checkerboard shifted during the zero-reference observation")
    for index in range(len(stations), report["planned_stations"]):
        check_cancel(cancel_event)
        if index:
            seconds = report["time_at_reference_s"]
            if returning:
                current = drive.monitor()
                _require_idle(current)
                if abs(encoder_phase_delta(last_phase, encoder_phase(current["encoder_words"]))) > FACTORY_STILL_SPAN_COUNTS:
                    raise RuntimeError("Motor phase changed since verified stop")
                available = budget - total_counts - index * 2 * FACTORY_STILL_SPAN_COUNTS
                seconds = min(seconds, (available / COUNTS_PER_MOTOR_TURN - .5) / 2)
                if seconds < .18:
                    raise RuntimeError("Insufficient outbound travel for protected forward step")
            if report.get("laser_round_trip") and index == 2:
                outbound = motions[0]
                current = drive.monitor()
                _require_idle(current)
                last = encoder_phase(outbound["final_stopped"][-1]["encoder_words"])
                gap = abs(encoder_phase_delta(last, encoder_phase(current["encoder_words"])))
                if gap > FACTORY_STILL_SPAN_COUNTS:
                    raise RuntimeError("Motor phase differs from verified reverse stop")
                available = -outbound["settled_net_encoder_counts"] - FACTORY_STILL_SPAN_COUNTS
                seconds = min(1., (available / COUNTS_PER_MOTOR_TURN - .5) / 2)
                if seconds < .18:
                    raise RuntimeError("Insufficient recorded travel for protected forward leg")
                direction = 1
            if report.get("axis_pause") and "axis_resume_station" not in report:
                lock = Path(report["resumed_from"]["path"]).parent / "axis_resume_once.lock"
                with lock.open("x",encoding="utf-8") as claim:
                    claim.write(str(directory))
                report["axis_resume_station"] = index
            motion = run_verified_trial(drive, journal, profile, direction=direction,
                                        seconds=seconds, cancel_event=cancel_event)
            motions.append(motion)
            require_motion_completed(motion)
            delta = motion["settled_net_encoder_counts"]
            if returning:
                if (not motion["cleanup_stop"]["confirmed"] or not motion["restored_parameters"]
                        or motion["restored_parameters"] != motion["original_parameters"] or delta > available):
                    raise RuntimeError("Unverified axis return displacement or stop")
                last_phase = encoder_phase(motion["final_stopped"][-1]["encoder_words"])
            if report.get("laser_round_trip"):
                if (not motion["cleanup_stop"]["confirmed"] or not motion["restored_parameters"]
                        or motion["restored_parameters"] != motion["original_parameters"]):
                    raise RuntimeError("Incomplete drive stop or profile restoration")
                if index == 2 and delta > available:
                    raise RuntimeError("Forward displacement exceeds the reverse travel budget")
            total_counts += delta
            if not 0 < delta * direction <= 4 * COUNTS_PER_MOTOR_TURN or abs(total_counts) > 40 * COUNTS_PER_MOTOR_TURN:
                raise RuntimeError("Unexpected accumulated motor travel. Acquisition stopped.")
            time.sleep(acceptance["post_restore_settle_s"])
        label = f"station_{index:02d}"
        grid = stationary_frames(camera, identity, drive, journal, directory, label, report, cancel_event)
        if secondary is not None:
            other_camera, other_identity = secondary
            other_label = label + "_secondary"
            other_grid = stationary_frames(other_camera, other_identity, drive, journal, directory, other_label, report, cancel_event)
            if returning and index == 0:
                shifts = [grid_displacement(a,b) for a,b in zip(endpoint,(grid,other_grid))]
                report["reverse_endpoint_checks"] = shifts
                if any(s["max_px"] > .5 for s in shifts):
                    raise ValueError("Current board differs from the reverse endpoint")
            samples = (report["stationary_checks"][label]["motor_samples"]
                       + report["stationary_checks"][other_label]["motor_samples"])
            pair_span = _encoder_span(samples)
            report.setdefault("stereo_stations", {})[label] = dict(secondary_group=other_label,
                                                                   encoder_span_counts=pair_span)
            if pair_span > FACTORY_STILL_SPAN_COUNTS:
                raise RuntimeError(f"{label}: motor encoder changed between camera observations")
        role = "holdout" if (index == 0 and report.get("initial_holdout")) or index in (2, 6, 10) else "fit"
        if report.get("laser_round_trip"):
            role = "reference" if index == 0 else "holdout"
        station = {"name": label, "role": role, "cumulative_motor_encoder_counts": total_counts}
        if previous is not None:
            station["corner_displacement"] = grid_displacement(previous, grid)
        duplicate = distinct_views.match_or_add(grid, tuple(camera.acquisition_window["size_px"]), label)
        if duplicate is not None:
            raise RuntimeError(f"Checkerboard repeats the view at {duplicate}. Acquisition stopped.")
        stations.append(station)
        previous = grid
        journal.event("calibration_station", **station)
        print(f"{mode} station {index + 1}/{report['planned_stations']} captured ({role})", flush=True)
        if on_progress is not None:
            on_progress({'phase': 'station_captured', 'station': index + 1,
                         'total': report['planned_stations'], 'role': role})


def main(argv=None, workflow_context=None, cancel_event=None, on_progress=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-confirmation", required=True)
    parser.add_argument("--serial", default="DB3020797")
    parser.add_argument("--secondary-serial", help="Also capture the same stationary board with this camera")
    parser.add_argument("--mode", choices=("trial", "intrinsics", "laser", "axis"), default="trial")
    parser.add_argument("--initial-holdout", action="store_true",
                        help="Designate the initial laser station as validation before acquisition")
    parser.add_argument("--stereo-laser-6ms", action="store_true",
                        help="Use the current stereo rig's 6 ms exposure and stripe-masked checkerboard detector")
    parser.add_argument("--axis-return-from", type=Path,
                        help="Bound forward axis acquisition to the measured travel of a completed reverse run")
    parser.add_argument("--axis-zero-check", type=Path,
                        help="Verified zero-only check between the interrupted bounded return and its one resume")
    parser.add_argument("--laser-round-trip", action="store_true",
                        help="One 2 s reverse leg and a forward leg of at most 1 s within measured reverse travel")
    parser.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--stations", type=int, choices=range(1, 12), default=11,
                        help="Number of stopped stations, at most the existing eleven-station envelope")
    parser.add_argument('--laser-aware-stability', action='store_true',
                        help='Check the same 0.5 px stationary limit on common laser-free corners')
    parser.add_argument("--resume", type=Path, help="Resume once from an aborted enable check with verified cleanup")
    parser.add_argument("--observe-forward-zero", action="store_true",
                        help="Run an observation-only zero-reference test before an explicitly requested resume")
    parser.add_argument('--cancel-file', type=Path,
                        help='Cooperative cancellation; waits for capture/drive stop and restoration, never kills a motor process')
    args = parser.parse_args(argv)
    if args.axis_return_from and (args.mode != "axis" or args.direction != "forward"
            or not args.secondary_serial or args.stations != 7 or bool(args.resume) != bool(args.axis_zero_check)):
        parser.error("Axis return requires seven forward stereo stations; resume requires a zero-check report")
    if args.axis_zero_check and not (args.axis_return_from and args.resume):
        parser.error("Axis zero check is only used for a bounded return resume")
    if args.laser_round_trip and (not args.stereo_laser_6ms or args.direction != "reverse"
            or args.stations != 3 or args.resume or args.initial_holdout):
        parser.error("The stereo laser round trip requires three stations, reverse first, and a fresh run")
    if args.initial_holdout and (args.mode != "laser" or args.resume):
        parser.error("--initial-holdout requires a fresh laser acquisition")
    if args.stereo_laser_6ms and (args.mode != "laser" or not args.secondary_serial or args.resume):
        parser.error("The 6 ms stereo laser profile requires a fresh two-camera laser acquisition")
    if args.stereo_laser_6ms:
        args.laser_aware_stability = True
    if args.secondary_serial and (args.mode == "trial" or args.observe_forward_zero or args.secondary_serial == args.serial):
        parser.error("Stereo stations require distinct cameras in regular station acquisition mode")
    if args.laser_aware_stability and args.mode != 'laser':
        parser.error('Laser-aware stability requires laser mode')
    if not args.site_confirmation.strip():
        parser.error("Current on-site confirmation is required")
    if args.resume and args.mode == "trial":
        parser.error("Only automatic station acquisition can be resumed")
    if args.observe_forward_zero and not args.resume:
        parser.error("The observation requires a verified resume point")
    if args.direction == "reverse" and (args.mode == "trial" or args.observe_forward_zero):
        parser.error("Reverse direction is supported for station acquisition")
    key = run_id()
    directory = ROOT / "captures" / "turntable_calibration_trial" / key
    output = ROOT / "results" / "calibration" / f"{key}_turntable_{args.mode}"
    directory.mkdir(parents=True)
    output.mkdir(parents=True)
    report_path = output / "report.json"
    print(report_path, flush=True)
    report = {"status": "started", "started_utc": utc_now(), "groups": {},
              "stripe_masked_board": args.stereo_laser_6ms,
              "initial_holdout": args.initial_holdout,
              "laser_aware_stability": args.laser_aware_stability,
              "site_confirmation": args.site_confirmation, "direction": args.direction, "mode": args.mode,
              "laser_state": {"trial": "as_found_before_intrinsics", "intrinsics": "off_operator_confirmed",
                              "axis": "off_operator_confirmed",
                              "laser": "both_on_operator_confirmed"}[args.mode],
              "time_at_reference_s": 2.0, "reference_motor_rpm": 100 if args.direction == "forward" else -100,
              "acceptance": {"max_stationary_corner_shift_px": .5, "min_between_station_corner_rms_px": 12,
                             "station_distinctness": "existing TargetViewIndex, maximum corresponding corner shift 0.5 px",
                             "post_restore_settle_s": .6},
              "capture_dir": str(directory), "serial_journal": str(output / "serial.jsonl")}
    if args.mode != "trial":
        report.update(planned_stations=args.stations, motions=[], stations=[])
    if args.axis_return_from:
        report.update(axis_return_from=str(args.axis_return_from.resolve()), time_at_reference_s=1.55)
    if args.laser_round_trip:
        report.update(laser_round_trip=True, leg_directions=["reverse","forward"],
                      maximum_leg_seconds=[2.,1.])
    journal = Journal(Path(report["serial_journal"]))
    cancel_event = FileCancelEvent(args.cancel_file, external_event=cancel_event)
    report['cancellation_policy'] = 'Cooperative; existing verified drive stop/restore always finishes before exit'
    if workflow_context is not None:
        report['workflow_context'] = workflow_context
    sdk = camera = secondary_camera = None
    initialized = False
    try:
        check_cancel(cancel_event)
        if args.resume:
            path = args.resume.resolve()
            payload = path.read_bytes()
            prior = json.loads(payload)
            if bool(prior.get("axis_return_from")) != bool(args.axis_return_from):
                raise ValueError("Return resume requires the original bounded path")
            if prior.get("laser_round_trip"):
                raise ValueError("A two-leg laser run cannot be resumed as a single-direction sequence")
            last = prior["motions"][-1]
            if (prior["mode"] != args.mode or prior["status"] != "failed"
                    or ("resumed_from" in prior and not args.observe_forward_zero)
                    or not prior["stations"] or last["motion_trigger_attempted"]
                    or not last.get("cleanup_stop", {}).get("confirmed") or not last.get("restored_parameters")
                    or not last.get("error", "").startswith("零给定使能偏移")
                    or prior["planned_stations"] != report["planned_stations"]):
                raise ValueError("Previous run is not eligible for one resume after verified stop and restore")
            if (prior["camera"]["serial"] != args.serial or prior["laser_state"] != report["laser_state"]
                    or prior["direction"] != args.direction
                    or prior.get("secondary_camera", {}).get("serial") != args.secondary_serial):
                raise ValueError("Resume camera or laser state differs")
            for station in prior["stations"]:
                frames = list(prior["groups"][station["name"]])
                if args.secondary_serial:
                    group = prior["stereo_stations"][station["name"]]["secondary_group"]
                    frames.extend(prior["groups"][group])
                for frame in frames:
                    image = Path(frame["image"])
                    if hashlib.sha256(image.read_bytes()).hexdigest() != frame["image_sha256"]:
                        raise ValueError(f"Saved station image hash differs: {image}")
            report.update(resumed_from={"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()},
                          groups=prior["groups"], stations=prior["stations"], motions=prior["motions"])
            if args.axis_zero_check:
                report["axis_pause"] = checked_axis_pause(prior,args.axis_return_from,args.axis_zero_check)
                report["aborted_enable"] = report["motions"].pop()
            report["stationary_checks"] = prior["stationary_checks"]
            if args.secondary_serial:
                report["stereo_stations"] = prior["stereo_stations"]
        profile = load_verified_trial(ROOT / "configs" / "turntable_motion_guard.json")
        check_cancel(cancel_event)
        sdk = load_sdk(DEFAULT_IMPORT)
        initialize = getattr(sdk.MvCamera, "MV_CC_Initialize", None)
        if initialize:
            check(initialize(), "Initialize")
            initialized = True
        devices, descriptions = enumerate_devices(sdk, "gige")
        matches = [item for item in descriptions if item["serial"] == args.serial]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one camera with serial {args.serial}")
        identity = report["camera"] = matches[0]
        exposure = 20000 if args.mode in ("intrinsics", "axis") else 8000
        if args.stereo_laser_6ms:
            exposure = 6000
        camera = TriggerCamera(sdk, devices, identity["index"], exposure, 0)
        secondary = None
        if args.secondary_serial:
            other = [item for item in descriptions if item["serial"] == args.secondary_serial]
            if len(other) != 1:
                raise RuntimeError(f"Expected one camera with serial {args.secondary_serial}")
            report["secondary_camera"] = other[0]
            secondary_camera = TriggerCamera(sdk, devices, other[0]["index"], exposure, 0)
            secondary = secondary_camera, other[0]
        with serial.Serial("COM3", 9600, bytesize=8, parity="N", stopbits=2,
                           timeout=.01, write_timeout=.3) as port:
            drive = InternalDrive(port, journal)
            try:
                camera.__enter__()
                window = camera.acquisition_window
                if not window or window["offset_px"] != [0, 0] or window["size_px"] != window.get("max_size_px"):
                    raise RuntimeError("Calibration requires verified full-frame acquisition")
                if (camera.settings["ExposureTime"], camera.settings["Gain"]) != (exposure, 0):
                    raise RuntimeError("Unexpected exposure/gain readback")
                if secondary_camera:
                    secondary_camera.__enter__()
                    window = secondary_camera.acquisition_window
                    if (not window or window["offset_px"] != [0, 0] or window["size_px"] != window.get("max_size_px")
                            or (secondary_camera.settings["ExposureTime"], secondary_camera.settings["Gain"]) != (exposure, 0)):
                        raise RuntimeError("Secondary camera full frame or exposure/gain readback differs")
                if args.mode == "trial":
                    before = stationary_frames(camera, identity, drive, journal, directory, "before", report, cancel_event)
                    print("Baseline checkerboard stable. Starting one forward timed move.", flush=True)
                    report["motion"] = run_verified_trial(drive, journal, profile, direction=1, seconds=2.0,
                                                          cancel_event=cancel_event)
                    require_motion_completed(report['motion'])
                    time.sleep(report["acceptance"]["post_restore_settle_s"])
                    after = stationary_frames(camera, identity, drive, journal, directory, "after", report, cancel_event)
                    shift = report["between_station_corner_displacement"] = grid_displacement(before, after)
                    if shift["rms_px"] < report["acceptance"]["min_between_station_corner_rms_px"]:
                        raise RuntimeError("Measured image displacement is too small for this calibration step")
                else:
                    collect_stations(camera, identity, drive, journal, profile, directory, report, args.mode,
                                     observe_forward_zero=args.observe_forward_zero, cancel_event=cancel_event,
                                     on_progress=on_progress, secondary=secondary)
            finally:
                if camera.opened and exposure != 8000:
                    check(camera.cam.MV_CC_SetFloatValue("ExposureTime", 8000), "Restore session baseline exposure")
                    value = sdk.MVCC_FLOATVALUE()
                    check(camera.cam.MV_CC_GetFloatValue("ExposureTime", value), "Read restored exposure")
                    report["restored_exposure_us"] = value.fCurValue
                    if value.fCurValue != 8000:
                        raise RuntimeError("Baseline exposure restoration did not read back")
        report["status"] = "stop_capture_verified" if args.mode == "trial" else "station_capture_complete"
    except InterruptedError as exc:
        report.update(status='cancelled', error=str(exc), cancellation_requested=True)
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Operator interrupted")
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    finally:
        if secondary_camera:
            errors = secondary_camera.close()
            if errors:
                report.update(status="camera_release_unverified", secondary_camera_close_errors=errors)
        if camera:
            errors = camera.close()
            if errors:
                report.update(status="camera_release_unverified", camera_close_errors=errors)
        finalize = getattr(sdk.MvCamera, "MV_CC_Finalize", None) if initialized else None
        if finalize:
            report["sdk_finalize_code"] = finalize()
        journal.close()
        report["finished_utc"] = utc_now()
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        if on_progress is not None:
            on_progress({'phase': 'finished', 'status': report['status'], 'report_path': str(report_path)})
        print(json.dumps({key: report.get(key) for key in ("status", "error", "between_station_corner_displacement")},
                         ensure_ascii=False), flush=True)
    return (0 if report["status"] in ("stop_capture_verified", "station_capture_complete")
            else 130 if report['status'] == 'cancelled' else 1)


if __name__ == "__main__":
    raise SystemExit(main())
