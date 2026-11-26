"""P100S additive virtual-DI JOG, documented in YX manual PDF pp.79-84.

Default reads only. --prepare verifies virtual JOG with enable OFF and restores.
--execute qualifies enable with JOG OFF, then performs one <=0.5s/5RPM trial.
P3-30=2 preserves physical inputs. Physical DI mapping/limits are never written.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import time
import uuid

from p100s_jog import Journal, RtuDrive, crc16, require_still

VIRTUAL_MODE, VIRTUAL_STATE, VIRTUAL_DI1 = 0x11E, 0x11F, 0x126


def request_write(address, value):
    allowed = {21: range(1, 11), 22: (5,), 23: range(1, 11), 53: (0, 1),
               0x111: (0,), VIRTUAL_MODE: (0, 2), VIRTUAL_STATE: (0, 1),
               VIRTUAL_DI1: (0, 22)}
    if address not in allowed or value not in allowed[address]:
        raise ValueError("Outside additive JOG write limits")
    body = struct.pack(">BBHH", 1, 6, address, value)
    return body + struct.pack("<H", crc16(body))


class VirtualDrive(RtuDrive):
    stop_writes = RtuDrive.stop_writes | {(VIRTUAL_STATE, 0)}
    def write(self, address, value):
        request = request_write(address, value)
        if self.exchange(request) != request:
            raise RuntimeError("Write acknowledgement mismatch")
        if self.read(address)[0] != value:
            raise RuntimeError("Independent readback mismatch")


def stop(drive, log):
    failures = []
    for address in (53, VIRTUAL_STATE, 0x111):
        for attempt in range(2):
            try:
                drive.write(address, 0)
                break
            except Exception as exc:
                log.event("stop_write_error", address=address, attempt=attempt, error=str(exc))
        else:
            failures.append(address)
    if failures:
        raise RuntimeError("STOP UNVERIFIED; physical emergency stop required: " + repr(failures))
    samples = []
    for _ in range(3):
        sample = drive.monitor()
        require_still(sample)
        samples.append(sample)
        time.sleep(.1)
    final = {a: drive.read(a)[0] for a in (53, VIRTUAL_STATE, 0x111)}
    if any(final.values()):
        raise RuntimeError("Stop command state changed: " + repr(final))
    return {"confirmed": True, "samples": samples, "control_readback": final}


def run(drive, log, action="inspect"):
    result = {"action": action, "status": "started", "motion_trigger_attempted": False,
              "motion_observed_in_feedback": False, "measured_table_angle_deg": None}
    touched = False
    original = {}
    try:
        if drive.read(71, 3) != [1, 96, 0]:
            raise RuntimeError("Communication fingerprint mismatch")
        physical = drive.read(0x100, 6)
        original = {a: drive.read(a)[0] for a in (4, 21, 22, 23, 53, VIRTUAL_MODE, VIRTUAL_STATE, VIRTUAL_DI1)}
        forced = drive.read(0x10F, 5)
        virtual_functions = drive.read(VIRTUAL_DI1, 8)
        baseline = drive.monitor()
        result.update(original_parameters=original, physical_di=physical,
                      forced_inputs=forced, virtual_functions=virtual_functions, baseline=baseline)
        if action == "inspect":
            result["status"] = "inspection_complete"
            return result
        require_still(baseline)
        if physical != [1, 2, 3, 4, 0, 0] or forced != [0]*5 or virtual_functions != [0]*8:
            raise RuntimeError("Input mapping/state differs from cross-checked baseline")
        if original[4] != 1 or baseline["mode"] != 1 or original[22] != 5 or original[53] != 0:
            raise RuntimeError("Requires actual speed mode, source5, software enable OFF")
        if original[VIRTUAL_MODE] != 0 or original[VIRTUAL_STATE] != 0:
            raise RuntimeError("Existing virtual input configuration must be reviewed first")
        if not 1 <= original[21] <= 10 or not 1 <= original[23] <= 10:
            raise RuntimeError("Existing speed limits are outside prepared low-speed baseline")
        touched = True
        drive.write(21, 5)
        drive.write(23, 5)
        drive.write(VIRTUAL_DI1, 22)  # Virtual DI1 function = JOGP.
        drive.write(VIRTUAL_MODE, 2)  # Physical DI + virtual DI, not replacement.
        if drive.read(0x100, 6) != physical:
            raise RuntimeError("Physical input mapping changed")
        # Test the logical input with the motor disabled, never use SON here.
        drive.write(VIRTUAL_STATE, 1)
        probe = drive.monitor()
        result["disabled_virtual_probe"] = probe
        if probe["speed_rpm"] != 0 or probe["alarm"] or drive.read(53)[0] != 0:
            raise RuntimeError("Disabled input probe did not remain disabled/stationary")
        # This YX firmware reports first virtual DI at bit6 (six physical DIs).
        # Keep known single-bit variants explicit; never accept a multi-bit change.
        if probe["inputs"] not in (1, 16, 64):
            raise RuntimeError("Virtual DI did not appear as one isolated input in monitor")
        expected_inputs = probe["inputs"]
        drive.write(VIRTUAL_STATE, 0)
        require_still(drive.monitor())
        if action == "prepare":
            result["status"] = "disabled_virtual_input_verified"
            return result
        # Qualify communication with JOG OFF before sending the motion trigger.
        drive.write(53, 1)
        result["enable_samples"] = []
        for _ in range(5):
            sample = drive.monitor()
            require_still(sample)
            if sample["mode"] != 1:
                raise RuntimeError("Actual mode changed")
            result["enable_samples"].append(sample)
            time.sleep(.1)
        result["motion_trigger_attempted"] = True
        samples = result["motion_samples"] = []
        started = time.monotonic()
        try:
            drive.write(VIRTUAL_STATE, 1)
            while time.monotonic() - started < .5:
                sample = drive.monitor()
                samples.append(sample)
                log.event("virtual_motion_feedback", elapsed=time.monotonic()-started, **sample)
                if (sample["alarm"] or sample["mode"] != 1 or
                        sample["inputs"] != expected_inputs or abs(sample["speed_rpm"]) > 8):
                    raise RuntimeError("Fault/mode/input/overspeed check failed")
                if getattr(log, "error", None):
                    raise RuntimeError("Logging failed during motion")
                time.sleep(.02)
        finally:
            result["motion_interval_until_stop_attempt_s"] = time.monotonic()-started
            result["post_motion_stop"] = stop(drive, log)
        result["motion_observed_in_feedback"] = any(s["speed_rpm"] != 0 for s in samples)
        result["status"] = ("motor_motion_and_stop_verified" if result["motion_observed_in_feedback"]
                            else "stop_verified_but_no_motion_observed")
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        if touched:
            try:
                result["cleanup_stop"] = stop(drive, log)
                for address in (VIRTUAL_MODE, VIRTUAL_DI1, 21, 23, 22):
                    drive.write(address, original[address])
                result["restored_parameters"] = {a: drive.read(a)[0] for a in original}
                if drive.read(0x100, 6) != result["physical_di"]:
                    raise RuntimeError("Physical input mapping differs after restore")
            except Exception as exc:
                result["cleanup_error"] = str(exc)
                result["status"] = ("stop_unverified_use_physical_emergency_stop"
                                    if "cleanup_stop" not in result else "restore_failed_motor_disable_verified")
        log.event("additive_virtual_jog_result", **result)
    return result


def main():
    import serial
    import serial.tools.list_ports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.prepare or args.execute:
        parser.error("The original low-limit virtual JOG profile has been retired")
    root = Path("results/turntable_jog")
    root.mkdir(parents=True, exist_ok=True)
    key = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8]+"_virtual"
    log = Journal(root/(key+".jsonl"))
    result = {"status": "failed"}
    try:
        name = args.port
        if not name:
            matches = [p.device for p in serial.tools.list_ports.comports() if p.vid==0x1A86 and p.pid==0x7523]
            if len(matches)!=1: raise RuntimeError("Expected one CH340")
            name = matches[0]
        with serial.Serial(name,9600,bytesize=8,parity="N",stopbits=2,timeout=.01,write_timeout=.3) as port:
            result = run(VirtualDrive(port,log),log)
            result["port"] = name
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        log.close()
        path = root/(key+".json")
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","error","motion_trigger_attempted","motion_observed_in_feedback","cleanup_error") if k in result},ensure_ascii=False))
    print("Report:",path.resolve())
    return 0 if result["status"] in ("inspection_complete","disabled_virtual_input_verified","motor_motion_and_stop_verified") else 1


if __name__ == "__main__":
    raise SystemExit(main())
