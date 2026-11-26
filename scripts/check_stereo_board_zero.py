"""One standard forward zero-reference check with independent stereo image recording."""
import json
import time
from collections import deque
from contextlib import ExitStack
from threading import Event, Thread

import numpy as np
import serial

from capture_turntable_calibration_trial import grid_displacement
from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk, save_frame
from p100s_factory_timed_trial import _require_idle, load_verified_trial, run_verified_trial
from p100s_internal_speed import InternalDrive
from p100s_jog import Journal
from scanner_app.core import ROOT, detect_board, run_id


def grid(frame):
    pixels, meta = frame
    image = np.frombuffer(pixels, np.uint8).reshape(meta["height"], meta["width"])
    result = detect_board(image, 11, 8)
    if not result["found"]:
        raise ValueError("Incomplete checkerboard")
    return np.asarray(result["corners"]).reshape(8, 11, 2)


def main():
    key = run_id()
    output = ROOT / "results/turntable_modbus" / (key + "_stereo_zero")
    raw = ROOT / "captures/stereo_zero" / key
    output.mkdir()
    raw.mkdir(parents=True)
    report = {"capture_dir": str(raw), "samples": [], "images": {}, "status": "started"}
    print(output, flush=True)
    try:
        with ExitStack() as stack:
            sdk = load_sdk(DEFAULT_IMPORT)
            if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
                check(sdk.MvCamera.MV_CC_Initialize(), "Initialize")
                stack.callback(sdk.MvCamera.MV_CC_Finalize)
            devices, identities = enumerate_devices(sdk, "gige")
            cameras = {}
            for sn in ("DB3020797", "DB3459285"):
                identity, = [d for d in identities if d["serial"] == sn]
                cam = stack.enter_context(TriggerCamera(sdk, devices, identity["index"], 20000, 0))
                cameras[sn] = cam
            journal = Journal(output / "serial.jsonl")
            stack.callback(journal.close)
            port = stack.enter_context(serial.Serial("COM3", 9600, bytesize=8, parity="N", stopbits=2,
                                                    timeout=.01, write_timeout=.3))
            drive = InternalDrive(port, journal)
            profile = load_verified_trial(ROOT / "configs/turntable_motion_guard.json")
            _require_idle(drive.monitor())
            base = {sn:cam.capture() for sn,cam in cameras.items()}
            references = {sn:grid(frame) for sn,frame in base.items()}
            latest = {sn:[] for sn in cameras}
            lead = {sn:deque(maxlen=6) for sn in cameras}
            stop, cancel, ready = Event(), Event(), Event()
            camera_errors = []
            active = Event()
            seen_enable = Event()

            def sample(feedback, phase):
                report["samples"].append({"stamp_ns":time.perf_counter_ns(), "phase":phase})
                if phase == "qualifying":
                    seen_enable.set()
                    active.set()
                elif phase == "stopping":
                    active.clear()

            def record():
                try:
                    while not stop.is_set():
                        for sn, cam in cameras.items():
                            frame = cam.capture(timeout_ms=2000)
                            if active.is_set() and len(latest[sn]) < 24:
                                latest[sn].append(frame)
                            elif not seen_enable.is_set():
                                lead[sn].append(frame)
                        ready.set()
                except Exception as exc:
                    camera_errors.append(str(exc))
                    cancel.set()
                    ready.set()

            worker = Thread(target=record)
            worker.start()
            try:
                if not ready.wait(6) or camera_errors:
                    raise RuntimeError("Stereo recording unavailable")
                report["trial"] = run_verified_trial(drive,journal,profile,direction=1,seconds=.1,
                    cancel_event=cancel,check_only=True,observe_forward_zero=False,on_sample=sample)
            finally:
                stop.set()
                worker.join()
                report["camera_errors"] = camera_errors
            trial = report["trial"]
            report["status"] = trial["status"]
            if not trial.get("cleanup_stop",{}).get("confirmed") or not trial.get("restored_parameters"):
                raise RuntimeError("Drive cleanup unverified")
            _require_idle(drive.monitor())
            times = [s["stamp_ns"] for s in report["samples"] if s["phase"] == "qualifying"]
            for sn, cam in cameras.items():
                frames = [("before",base[sn])]
                frames.extend((f"lead_{i}",f) for i,f in enumerate(lead[sn]))
                for i, f in enumerate(latest[sn]):
                    m = f[1]
                    inside = times and times[0] <= m["trigger_perf_counter_ns"] <= m["received_perf_counter_ns"] <= times[-1]
                    frames.append((f"enabled_{i}" if inside else f"boundary_{i}", f))
                if not camera_errors:
                    frames.append(("after",cam.capture()))
                rows = report["images"][sn] = []
                for label, (pixels, meta) in frames:
                    path = raw / f"{sn}_{label}.png"
                    meta.update(camera_serial=sn, laser_state="off_operator_confirmed")
                    save_frame(pixels,meta,path)
                    row = {"phase":label,"image":str(path),"sha256":meta["image_sha256"]}
                    rows.append(row)
                    try:
                        row.update(grid_displacement(references[sn],grid((pixels,meta))))
                    except ValueError as exc:
                        row["error"] = str(exc)
    except Exception as exc:
        report["error"] = str(exc)
    finally:
        (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report["status"],report.get("error",""),report.get("trial",{}).get("error",""),flush=True)


if __name__ == "__main__":
    main()
