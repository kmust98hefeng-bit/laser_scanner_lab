"""Photographically checked positive return along a recorded negative laser-board run."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
from threading import Event

import cv2
import numpy as np
import serial

from capture_turntable_calibration_trial import stationary_frames, grid_displacement
from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk, save_frame
from p100s_factory_timed_trial import (COUNTS_PER_MOTOR_TURN, _encoder_span, _require_idle,
                                       load_verified_trial, run_verified_trial)
from p100s_internal_speed import InternalDrive, encoder_phase, encoder_phase_delta
from p100s_jog import Journal
from scanner_app.core import ROOT, run_id
from scanner_app.target_views import grid_orientations
from solve_turntable_calibration import detect_stripe_masked_board, laser_free_corners, stereo_board_stripes


def read_frame(frame):
    path = Path(frame["image"])
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != frame["image_sha256"]:
        raise ValueError(f"Source frame hash differs: {path}")
    return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)


def aligned(grid, reference):
    return min(grid_orientations(grid), key=lambda g: np.linalg.norm(g - reference))


def endpoint_corners(ref, primary):
    if primary:
        board = detect_stripe_masked_board(ref)
        if not board["found"]:
            raise ValueError("Missing full primary endpoint board")
        corners = np.asarray(board["corners"], np.float32)
        stripes = stereo_board_stripes(ref,corners)
        safe = laser_free_corners(corners,stripes,26)
        return corners[safe].reshape(-1,1,2)
    # The rightmost column is outside the secondary image at the outbound end.
    opened = cv2.morphologyEx(ref,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    norm = cv2.convertScaleAbs(opened,alpha=220/max(1,np.percentile(ref[::4,::4],95)))
    ok, corners, meta = cv2.findChessboardCornersSBWithMeta(norm,(6,5),
        cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_LARGER | cv2.CALIB_CB_EXHAUSTIVE)
    if not ok or sorted(meta.shape) != [8,10]:
        raise ValueError("Expected the visible 8-by-10 endpoint grid")
    return corners


def verify_endpoint_image(ref, live, p):
    # Use reference checkerboard landmarks selected before reading the live frame.
    if ref.shape != live.shape:
        raise ValueError("Different endpoint image sizes")
    if len(p) < 60 or np.ptp(p[:, 0, 0]) < 300 or np.ptp(p[:, 0, 1]) < 300:
        raise ValueError("Insufficient distributed endpoint features")
    q, st, _ = cv2.calcOpticalFlowPyrLK(ref, live, p, None, winSize=(21,21), maxLevel=2)
    back, rt, _ = cv2.calcOpticalFlowPyrLK(live, ref, q, None, winSize=(21,21), maxLevel=2)
    if not np.all(st) or not np.all(rt) or np.max(np.linalg.norm(back-p, axis=2)) > .5:
        raise ValueError("Endpoint feature correspondence failed")
    delta = np.linalg.norm(q-p,axis=2)
    if not np.all(np.isfinite(delta)) or delta.max() > .5:
        raise ValueError(f"Endpoint features moved: max {delta.max():.3f} px")
    return {"count":len(p), "rms_px":float(np.sqrt(np.mean(delta**2))), "max_px":float(delta.max())}


def sources(paths):
    first, second, end = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    ids = [first[k]["serial"] for k in ("camera", "secondary_camera")]
    for r in (first, second, end):
        if (r["mode"] != "laser" or r["direction"] != "reverse" or not r["stripe_masked_board"]
                or ids != [r[k]["serial"] for k in ("camera", "secondary_camera")]):
            raise ValueError("Incompatible laser run")
    if [len(r["motions"]) for r in (first,second,end)] != [2,1,0]:
        raise ValueError("Expected the recorded three outbound segments and static end check")
    motions = first["motions"] + second["motions"]
    last = None
    budget = 0
    for motion in motions:
        if (motion["status"] != "motor_motion_and_stop_verified" or not motion["cleanup_stop"]["confirmed"]
                or motion["original_parameters"] != motion["restored_parameters"]
                or not 0 < -motion["settled_net_encoder_counts"] <= 4*COUNTS_PER_MOTOR_TURN):
            raise ValueError("Unverified outbound displacement")
        start = encoder_phase(motion["baseline_samples"][0]["encoder_words"])
        if last is not None and abs(encoder_phase_delta(last,start)) > 8:
            raise ValueError("Outbound segments do not join")
        last = encoder_phase(motion["cleanup_stop"]["samples"][-1]["encoder_words"])
        budget -= motion["settled_net_encoder_counts"]
    anchors, directions, endpoint = [], [], []
    for label in ("station_00","station_00_secondary"):
        start_frame = first["groups"][label][0]
        mid_frame = second["groups"][label][0]  # Last fully visible outbound pose
        for f in (start_frame,mid_frame):
            read_frame(f)
        anchor = np.array(start_frame["corners_px"]).reshape(8,11,2)
        mid = aligned(np.array(mid_frame["corners_px"]).reshape(8,11,2),anchor)
        anchors.append(anchor)
        directions.append(mid-anchor)
        endpoint.append(read_frame(end["groups"][label][0]))
    mid_counts = -sum(m["settled_net_encoder_counts"] for m in first["motions"])
    return ids, budget, last, anchors, directions, endpoint, mid_counts


def resume_station(path, paths, ids, budget, last):
    payload = path.read_bytes()
    prior = json.loads(payload)
    moves = [s["motion"] for s in prior["steps"]]
    if (prior["status"] != "stopped" or "resumed_from" in prior or len(moves) < 2
            or prior["source_reports"] != [str(p.resolve()) for p in paths]
            or prior["outbound_counts"] != budget or len(prior["observations"]) != len(moves)-1
            or prior["laser_state"] != "both_on_operator_confirmed"):
        raise ValueError("Incompatible return history")
    failed = moves[-1]
    if (failed["motion_trigger_attempted"] is not False
            or not failed.get("error", "").startswith("零给定使能偏移")):
        raise ValueError("Expected a zero-reference abort before motion")
    remaining = budget
    allowance = 0
    for move in moves:
        cleanup = move["cleanup_stop"]
        if (not cleanup["confirmed"] or not move["original_parameters"]
                or move["original_parameters"] != move["restored_parameters"]
                or move["requested_motor_rpm"] != 100):
            raise ValueError("Missing verified forward stop and profile restoration")
        baseline = encoder_phase(move["baseline_samples"][0]["encoder_words"])
        gap = abs(encoder_phase_delta(last, baseline))
        if gap > 8:
            raise ValueError("Return phases are discontinuous")
        allowance += gap + _encoder_span(move["baseline_samples"])
        last = encoder_phase(cleanup["samples"][-1]["encoder_words"])
        if move is failed:
            allowance += abs(encoder_phase_delta(baseline, last))
        else:
            if move["status"] != "motor_motion_and_stop_verified" or not 0 < move["settled_net_encoder_counts"] <= remaining:
                raise ValueError("Unverified prior forward displacement")
            remaining -= move["settled_net_encoder_counts"]
        final = move["final_stopped"]
        for sample in final:
            _require_idle(sample)
        final_phase = encoder_phase(final[-1]["encoder_words"])
        drift = abs(encoder_phase_delta(last, final_phase))
        if len(final) < 3 or _encoder_span(final) > 8 or drift > 8:
            raise ValueError("Unstable restored stop")
        allowance += drift
        last = final_phase
    if remaining != prior["remaining_counts"]:
        raise ValueError("Inconsistent return budget")
    obs = prior["observations"][-1]
    if [o["serial"] for o in obs] != ids:
        raise ValueError("Return camera identity mismatch")
    images = []
    for o in obs:
        frames = [read_frame(f) for f in prior["groups"][o["group"]]]
        if len(frames) != 3:
            raise ValueError("Incomplete reference group")
        images.append(frames[0])
    return remaining - allowance - 8, last, obs, images, hashlib.sha256(payload).hexdigest()


def run(paths, confirmation, resume=None):
    ids, budget, last, anchors, directions, endpoint, mid_counts = sources(paths)
    profile = load_verified_trial(ROOT/"configs/turntable_motion_guard.json")
    key = run_id()
    out = ROOT/"results/calibration"/(key+"_laser_return")
    directory = ROOT/"captures/turntable_calibration_trial"/key
    out.mkdir(); directory.mkdir()
    report = dict(status="started", source_reports=[str(p.resolve()) for p in paths], groups={}, steps=[],
                  outbound_counts=budget, remaining_counts=budget, observations=[], endpoint_checks={},
                  site_confirmation=confirmation, laser_state="both_on_operator_confirmed",
                  laser_aware_stability=True, stripe_masked_board=True)
    print(out,flush=True)
    try:
        remaining, prev = budget, None
        if resume is not None:
            remaining,last,prev,endpoint,digest = resume_station(resume,paths,ids,budget,last)
            report.update(resumed_from={"path":str(resume.resolve()),"sha256":digest},
                          remaining_counts=remaining, starting_counts_available=remaining)
        with ExitStack() as stack:
            sdk = load_sdk(DEFAULT_IMPORT)
            if hasattr(sdk.MvCamera,"MV_CC_Initialize"):
                check(sdk.MvCamera.MV_CC_Initialize(),"Initialize")
                stack.callback(lambda: check(sdk.MvCamera.MV_CC_Finalize(),"Finalize"))
            devices, descriptions = enumerate_devices(sdk,"gige")
            cameras = []
            for sn,ref in zip(ids,endpoint):
                d, = [item for item in descriptions if item["serial"]==sn]
                camera = stack.enter_context(TriggerCamera(sdk,devices,d["index"],6000,0))
                w = camera.acquisition_window
                if (not w or w["size_px"] != list(ref.shape[::-1]) or w["offset_px"] != [0,0]
                        or w["size_px"] != w["max_size_px"] or camera.settings["ExposureTime"] != 6000
                        or camera.settings["Gain"] != 0):
                    raise ValueError("Unexpected camera settings for optical return")
                cameras.append((camera,d))
            journal = Journal(out/"serial.jsonl")
            stack.callback(journal.close)
            port = stack.enter_context(serial.Serial("COM3",9600,bytesize=8,parity="N",stopbits=2,timeout=.01,write_timeout=.3))
            drive = InternalDrive(port,journal)
            samples = []
            for i,(cam,d) in enumerate(cameras):
                checks = report["endpoint_checks"][ids[i]] = []
                landmarks = endpoint_corners(endpoint[i],primary=i==0 or resume is not None)
                for j in range(3):
                    pre = drive.monitor(); _require_idle(pre)
                    pixels,meta = cam.capture()
                    post = drive.monitor(); _require_idle(post)
                    samples.extend((pre,post))
                    meta.update(camera=d, motor_feedback_before=pre, motor_feedback_after=post,
                                laser_state=report["laser_state"], table_angle_deg=None)
                    file = directory/f"start_{ids[i]}_{j}.png"
                    save_frame(pixels,meta,file)
                    checks.append(verify_endpoint_image(endpoint[i], np.frombuffer(pixels,np.uint8).reshape(endpoint[i].shape), landmarks))
            if _encoder_span(samples)>8:
                raise ValueError("Encoder changed at start")
            # A shorter first interval samples a pose between outbound stations.
            for index in range(1 if resume is not None else 12):
                phase=drive.monitor()
                _require_idle(phase)
                if abs(encoder_phase_delta(last,encoder_phase(phase["encoder_words"])))>8:
                    raise RuntimeError("Motor phase differs from verified stop")
                seconds=min(1.55,(remaining/COUNTS_PER_MOTOR_TURN-.5)/2)
                if prev:
                    optical_counts = min(v["signed_progress"] for v in prev) * mid_counts
                    seconds = min(seconds, optical_counts / (100 / 60 * COUNTS_PER_MOTOR_TURN))
                if seconds<.18:
                    raise RuntimeError("Remaining travel is below the protected return step")
                if resume is not None:
                    with (resume.parent/"positive_resume_once.lock").open("x",encoding="ascii") as claim:
                        claim.write(key)
                motion=run_verified_trial(drive,journal,profile,direction=1,seconds=seconds,cancel_event=Event())
                report["steps"].append(dict(seconds=seconds,motion=motion))
                if (motion["status"]!="motor_motion_and_stop_verified" or not motion.get("cleanup_stop",{}).get("confirmed")
                        or not motion.get("restored_parameters")):
                    raise RuntimeError(motion.get("cleanup_error") or motion.get("error") or motion["status"])
                delta=motion["settled_net_encoder_counts"]
                if not 0<delta<=remaining:
                    raise RuntimeError("Return travel exceeds recorded outbound displacement")
                remaining-=delta;report["remaining_counts"]=remaining
                last=encoder_phase(motion["cleanup_stop"]["samples"][-1]["encoder_words"])
                time.sleep(.6)
                obs=[]; combined=[]
                for i,(cam,d) in enumerate(cameras):
                    label=f"return_{index+1:02d}_{ids[i]}"
                    grid=stationary_frames(cam,d,drive,journal,directory,label,report)
                    combined.extend(report["stationary_checks"][label]["motor_samples"])
                    err=aligned(grid,anchors[i])-anchors[i]
                    obs.append(dict(serial=ids[i],group=label,rms_px=float(np.sqrt(np.mean(np.sum(err**2,axis=2)))),
                                    signed_progress=float(np.sum(err*directions[i])/np.sum(directions[i]**2))))
                if _encoder_span(combined)>8:
                    raise RuntimeError("Encoder changed across the camera pair")
                report["observations"].append(obs)
                print(index+1,obs,remaining,flush=True)
                if max(x["rms_px"] for x in obs)<=.5:
                    report["status"]="initial_pose_verified"; break
                if any(not 0 < x["signed_progress"] < budget/mid_counts for x in obs) or (prev and any(
                        x["rms_px"]>=y["rms_px"] for x,y in zip(obs,prev))):
                    raise RuntimeError("Optical target crossed or return failed to approach")
                prev=obs
                if resume is not None:
                    report["status"]="supplemental_station_captured"
                    break
            else:
                raise RuntimeError("Return step budget exhausted")
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status="stopped",error=str(exc) or type(exc).__name__)
    finally:
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print(report["status"],report.get("error",""),flush=True)
    return int(report["status"] not in ("initial_pose_verified","supplemental_station_captured"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",nargs=3,type=Path)
    parser.add_argument("--site-confirmation",required=True)
    parser.add_argument("--resume-once",type=Path)
    args=parser.parse_args()
    if not args.site_confirmation.strip():
        parser.error("Current return-path confirmation required")
    raise SystemExit(run(args.reports,args.site_confirmation,args.resume_once))
