"""P100S bounded RS485 JOG trial using a cross-checked register map.

Default: read-only inspection. --prepare checks writes with enable OFF, then
restores configuration. --execute runs once, <=1 second at <=10 motor RPM.
--stage leaves low-speed settings in place with enable OFF for a manual restart.
Software stop cannot replace a physical emergency stop on communication loss.
No P4 positioning, fault clearing, EEPROM reset or limit bypass is implemented.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import sys
import time
import uuid

from turntable_modbus_identify import crc16, read_request
from p100s_readback import validate_reply
from luma_runtime import resource_root

PA_MODE, PA_JOG_SPEED, PA_SOURCE, PA_MAX_SPEED, PA_ENABLE = 4, 21, 22, 23, 53
P3_FORCE_JOG = 0x0111  # P3-17, bit5 JOGP, bit6 JOGN
READBACKS = (4, 21, 22, 23, 53)
WRITABLE = {4, 21, 22, 23, 53, P3_FORCE_JOG}
DRIVE_LIMIT_PA = (23, 34, 35)
VIRTUAL_DI_STATE = 0x11F


def factory_pa_defaults():
    """Return the factory readback profile as raw Modbus words."""
    path = resource_root() / "configs" / "p100s_factory_defaults.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(address): word for address, word in data["pa"].items()}


def motion_lock_reason(path):
    try:
        guard = json.loads(path.read_text(encoding="utf-8"))
        return guard.get("reason", "转台运动验收未完成") if guard.get("locked", True) else None
    except (OSError, ValueError):
        return "运动验收状态无法读取，禁止启动"


def signed16(value):
    return value - 65536 if value & 0x8000 else value


def write_request(address, value):
    if address not in WRITABLE:
        raise ValueError("Address outside this trial's write allowlist")
    if not 0 <= value <= 65535:
        raise ValueError("Value is not uint16")
    body = struct.pack(">BBHH", 1, 6, address, value)
    return body + struct.pack("<H", crc16(body))


class Journal:
    def __init__(self, path):
        self.stream = path.open("x", encoding="utf-8")
        self.error = None

    def event(self, kind, **data):
        record = {"utc": datetime.now(timezone.utc).isoformat(),
                  "monotonic": time.monotonic(), "kind": kind, **data}
        try:
            self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.stream.flush()
        except OSError as exc:
            self.error = str(exc)
            print(f"Log failure: {exc}; only reads and stop writes may continue", file=sys.stderr)

    def close(self):
        self.stream.close()


class RtuDrive:
    stop_writes = frozenset({(PA_ENABLE, 0), (P3_FORCE_JOG, 0)})
    def __init__(self, port, journal, response_timeout=0.3):
        self.port, self.journal = port, journal
        self.response_timeout = response_timeout

    def exchange(self, request):
        if request[1] == 6:
            address = int.from_bytes(request[2:4], "big")
            value = int.from_bytes(request[4:6], "big")
            pa = address - 0x80 if 0x80 <= address < 0x100 else address
            if pa in (*DRIVE_LIMIT_PA, 50) and value != factory_pa_defaults()[pa]:
                raise RuntimeError(f"PA{pa} is restricted to the verified factory limit")
            if value and (pa == PA_ENABLE or address == VIRTUAL_DI_STATE):
                factory = factory_pa_defaults()
                actual = dict(zip(DRIVE_LIMIT_PA, self.read(23) + self.read(34, 2)))
                if actual != {a: factory[a] for a in DRIVE_LIMIT_PA}:
                    raise RuntimeError("Drive limits differ from the verified factory values")
        self.port.reset_input_buffer()
        self.journal.event("tx_attempt", hex=request.hex(), function=request[1])
        if getattr(self.journal, "error", None) and request[1] == 6:
            address = int.from_bytes(request[2:4], "big")
            value = int.from_bytes(request[4:6], "big")
            if (address, value) not in self.stop_writes:
                raise RuntimeError("Logging failed: configuration/start writes blocked")
        if self.port.write(request) != len(request):
            raise RuntimeError("Incomplete serial write")
        self.port.flush()
        deadline = time.monotonic() + self.response_timeout
        received = bytearray()
        target = None
        while time.monotonic() < deadline:
            if target is not None and len(received) >= target:
                break
            received.extend(self.port.read(1))
            if len(received) >= 3 and target is None:
                target = (5 if received[1] & 0x80 else
                          8 if received[1] == 6 else received[2] + 5)
                if target > 255:
                    raise RuntimeError("Oversize response")
        reply = bytes(received)
        self.journal.event("rx", hex=reply.hex())
        time.sleep(0.005)  # >3.5 characters at 9600 8N2
        if len(reply) < 5 or crc16(reply[:-2]) != int.from_bytes(reply[-2:], "little"):
            raise RuntimeError("No complete CRC-valid reply")
        if reply[0] != 1 or reply[1] != request[1]:
            raise RuntimeError(f"Unexpected/exception response: {reply.hex()}")
        return reply

    def read(self, address, count=1):
        request = read_request(1, address, count)
        return validate_reply(request, self.exchange(request))

    def write(self, address, value):
        # The PA53 volatile alias is quarantined: on this hardware enabling via
        # 0x00B5 was followed by reply loss. Standard PA53=0 recovered replies.
        request = write_request(address, value)
        if self.exchange(request) != request:
            raise RuntimeError("Write acknowledgement does not match request")
        # A local adapter echo is not proof of successful execution.
        actual = self.read(address)[0]
        if actual != value:
            raise RuntimeError(f"Write readback mismatch at {address:#x}: {actual} != {value}")

    def monitor(self):
        raw = self.read(0x1000, 21)
        return {"speed_rpm": signed16(raw[0]), "position_words": raw[1:3],
                "mode": raw[9], "speed_command_raw": signed16(raw[11]),
                "encoder_words": raw[13:15], "inputs": raw[15],
                "outputs": raw[16], "bus_voltage_raw": raw[18],
                "alarm": raw[19], "raw": raw}


def require_still(sample):
    if sample["alarm"] != 0:
        raise RuntimeError(f"Drive alarm {sample['alarm']}")
    if sample["speed_rpm"] != 0:
        raise RuntimeError("Motor is not stationary")
    if sample["inputs"] != 0:
        raise RuntimeError("External inputs active; do not override them")


def check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("用户请求停止")


def stop_and_check(drive, journal):
    """Try both independent command paths even if the first one fails."""
    failures = []
    # Disable first: live tests showed replies can disappear while enabled and
    # recover after standard PA53=0. Do not spend retries on JOG before disabling.
    for address in (PA_ENABLE, P3_FORCE_JOG):
        success = False
        for _ in range(2):
            try:
                drive.write(address, 0)
                success = True
                break
            except Exception as exc:
                journal.event("stop_write_error", address=address, error=str(exc))
        if not success:
            failures.append(address)
    if failures:
        raise RuntimeError(f"STOP NOT VERIFIED: writes failed at {failures}; use physical emergency stop")
    samples = []
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        sample = drive.monitor()
        journal.event("stop_feedback", **sample)
        if sample["alarm"]:
            raise RuntimeError(f"STOP/FAULT requires attention: alarm {sample['alarm']}")
        if sample["speed_rpm"] == 0:
            samples.append(sample)
            if len(samples) >= 3:
                return {"confirmed": True, "samples": samples,
                        "forced_jog": drive.read(P3_FORCE_JOG)[0],
                        "software_enable": drive.read(PA_ENABLE)[0]}
        else:
            samples.clear()
        time.sleep(0.1)
    raise RuntimeError("STOP NOT VERIFIED: speed feedback did not settle to zero; use emergency stop")


def qualify_enable(drive, journal, cancel_event=None):
    """One enable-only trial; JOG stays OFF and finally disables the motor."""
    result = {"action": "qualify_enable", "status": "started",
              "motion_trigger_attempted": False, "samples": []}
    attempted = False
    try:
        parameters = {a: drive.read(a)[0] for a in READBACKS}
        result["parameters"] = parameters
        if (parameters[4] != 1 or parameters[22] != 5 or parameters[53] != 0 or
                not 1 <= parameters[21] <= 10 or not 1 <= parameters[23] <= 10):
            raise RuntimeError("Enable-only check requires staged low-speed config and enable OFF")
        if drive.read(0x10F, 5) != [0] * 5 or drive.read(0x11E, 2) != [0, 0]:
            raise RuntimeError("Forced/virtual inputs must be clear")
        baseline = drive.monitor()
        require_still(baseline)
        if baseline["mode"] != 1:
            raise RuntimeError("Speed mode not active")
        check_cancel(cancel_event)
        attempted = True
        drive.write(PA_ENABLE, 1)
        for _ in range(5):
            check_cancel(cancel_event)
            sample = drive.monitor()
            journal.event("enable_only_feedback", **sample)
            require_still(sample)
            if sample["mode"] != 1:
                raise RuntimeError("Mode changed during enable-only check")
            result["samples"].append(sample)
            time.sleep(0.1)
        result["status"] = "enable_link_qualified_without_jog"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if attempted:
            try:
                result["stop"] = stop_and_check(drive, journal)
            except Exception as exc:
                result["stop_error"] = str(exc)
                result["status"] = "stop_unverified_use_physical_emergency_stop"
        journal.event("enable_qualification_result", **result)
    return result


def execute_qualified(drive, journal, rpm, seconds, restore_target=None, cancel_event=None):
    qualification = qualify_enable(drive, journal, cancel_event)
    if qualification["status"] != "enable_link_qualified_without_jog":
        return {"action": "execute", "motion_trigger_attempted": False,
                "motion_observed_in_feedback": False,
                "status": ("stop_unverified_use_physical_emergency_stop"
                           if qualification.get("stop_error") else "enable_qualification_failed"),
                "enable_qualification": qualification}
    result = trial(drive, journal, "execute", rpm, seconds, restore_target, cancel_event)
    result["enable_qualification"] = qualification
    return result


def trial(drive, journal, action="inspect", rpm=10, seconds=1, restore_target=None, cancel_event=None):
    if action not in ("inspect", "prepare", "stage", "execute"):
        raise ValueError("Unknown action")
    if not 1 <= rpm <= 10 or not 0.1 <= seconds <= 1:
        raise ValueError("Trial limited to 1..10 motor RPM and 0.1..1 second")
    result = {"action": action, "requested_motor_rpm": rpm,
              "requested_seconds": seconds, "motion_trigger_attempted": False,
              "motion_observed_in_feedback": False, "status": "started"}
    original = {}
    touched = False
    motion_samples = []
    try:
        if drive.read(71, 3) != [1, 96, 0]:
            raise RuntimeError("Communication identity/settings mismatch")
        if drive.read(0x100, 4) != [1, 2, 3, 4] or drive.read(0x114)[0] != 18:
            raise RuntimeError("Panel-cross-checked P3 mapping/configuration changed")
        original = {a: drive.read(a)[0] for a in READBACKS}
        force = drive.read(0x10F, 5)
        virtual = drive.read(0x11E, 2)
        baseline = drive.monitor()
        result.update(original_parameters=original, initial_forced_inputs=force,
                      initial_virtual_inputs=virtual, baseline=baseline)
        journal.event("baseline", **result)
        if action == "inspect":
            result["status"] = "inspection_complete"
            return result
        check_cancel(cancel_event)
        require_still(baseline)
        if original[PA_ENABLE] != 0 or force != [0] * 5 or virtual != [0, 0]:
            raise RuntimeError("Requires software enable OFF, no forced or virtual inputs")
        if original[PA_MODE] not in (0, 1) or original[PA_SOURCE] not in range(6):
            raise RuntimeError("Unexpected starting control configuration")
        # From now on, every exit attempts stop and safe configuration restore.
        touched = True
        for address, value in ((PA_JOG_SPEED, rpm), (PA_MAX_SPEED, rpm),
                               (PA_SOURCE, 5), (PA_MODE, 1)):
            check_cancel(cancel_event)
            drive.write(address, value)
        configured = drive.monitor()
        result["configured_feedback"] = configured
        require_still(configured)
        if configured["mode"] != 1 and action != "stage":
            raise RuntimeError("Actual control mode did not become speed mode; no automatic restart or enable")
        result["pre_motion_stop_check"] = stop_and_check(drive, journal)
        if action == "stage":
            result["staged_parameters"] = {a: drive.read(a)[0] for a in READBACKS}
            if result["staged_parameters"] != {4: 1, 21: rpm, 22: 5, 23: rpm, 53: 0}:
                raise RuntimeError("Staged configuration readback mismatch")
            result["status"] = "staged_disabled_manual_power_cycle_required"
        elif action == "prepare":
            result["status"] = "configuration_and_stop_writes_verified_without_motion"
        else:
            # JOG source is inactive, so enabling alone must leave speed zero.
            check_cancel(cancel_event)
            drive.write(PA_ENABLE, 1)
            armed = drive.monitor()
            require_still(armed)
            if armed["mode"] != 1:
                raise RuntimeError("Mode changed while arming")
            check_cancel(cancel_event)
            result["motion_trigger_attempted"] = True
            started = time.monotonic()
            try:
                drive.write(P3_FORCE_JOG, 1 << 5)
                while time.monotonic() - started < seconds:
                    check_cancel(cancel_event)
                    sample = drive.monitor()
                    motion_samples.append(sample)
                    journal.event("motion_feedback", elapsed=time.monotonic() - started, **sample)
                    if getattr(journal, "error", None):
                        raise RuntimeError("Logging failed during motion")
                    if sample["alarm"] or sample["mode"] != 1 or sample["inputs"] != 0:
                        raise RuntimeError("Fault/mode/input change during motion")
                    if abs(sample["speed_rpm"]) > rpm * 1.5:
                        raise RuntimeError("Speed feedback exceeds trial limit")
                    time.sleep(min(0.03, max(0, seconds - (time.monotonic() - started))))
            finally:
                result["motion_interval_until_stop_attempt_s"] = time.monotonic() - started
                result["post_motion_stop"] = stop_and_check(drive, journal)
            result["motion_observed_in_feedback"] = any(s["speed_rpm"] != 0 for s in motion_samples)
            result["status"] = ("motion_and_stop_verified_in_motor_feedback"
                                if result["motion_observed_in_feedback"] else
                                "stop_verified_but_no_motion_observed")
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["motion_samples"] = motion_samples
        if touched:
            try:
                result["cleanup_stop"] = stop_and_check(drive, journal)
            except Exception as exc:
                result["cleanup_stop_error"] = str(exc)
                result["status"] = "stop_unverified_use_physical_emergency_stop"
            # Never restore configuration unless disable and zero speed are verified.
            staged = result["status"] == "staged_disabled_manual_power_cycle_required"
            if "cleanup_stop" in result and not staged:
                try:
                    target = restore_target if restore_target is not None else original
                    for address in (PA_MODE, PA_SOURCE, PA_JOG_SPEED, PA_MAX_SPEED):
                        drive.write(address, target[address])
                    result["restored_parameters"] = {a: drive.read(a)[0] for a in READBACKS}
                    result["restored_feedback"] = drive.monitor()
                except Exception as exc:
                    result["restore_error"] = str(exc)
                    result["status"] = "configuration_restore_failed_motor_disable_verified"
        journal.event("trial_result", **result)
    return result


def main():
    import serial
    import serial.tools.list_ports
    parser = argparse.ArgumentParser(description="Read P100S status or request a stop. The old JOG trial is retired.")
    parser.add_argument("--port")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--stage", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--qualify-enable", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--stop", action="store_true", help="Clear JOG and disable, then check zero-speed feedback")
    group.add_argument("--execute", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepare or args.stage or args.qualify_enable or args.execute:
        parser.error("The original low-limit JOG profile has been retired. Use the panel or read-only inspection.")
    root = Path("results/turntable_jog")
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    journal = Journal(root / (run_id + ".jsonl"))
    result = {"status": "failed"}
    try:
        name = args.port
        if not name:
            matches = [p.device for p in serial.tools.list_ports.comports()
                       if p.vid == 0x1A86 and p.pid == 0x7523]
            if len(matches) != 1:
                raise RuntimeError("Expected exactly one CH340; specify --port")
            name = matches[0]
        print(f"Port: {name}", flush=True)
        with serial.Serial(name, 9600, bytesize=8, parity="N", stopbits=2,
                           timeout=0.01, write_timeout=0.3) as port:
            drive = RtuDrive(port, journal)
            if args.stop:
                result = {"action": "stop", "status": "stop_in_progress",
                          "motion_trigger_attempted": False}
                try:
                    result["stop"] = stop_and_check(drive, journal)
                    result["status"] = "stopped_in_motor_feedback"
                except Exception as exc:
                    result["status"] = "stop_unverified_use_physical_emergency_stop"
                    result["error"] = str(exc)
            else:
                result = trial(drive, journal)
        result["port"] = name
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        journal.event("fatal", **result)
    finally:
        journal.close()
        result["log_path"] = str((root / (run_id + ".jsonl")).resolve())
        with (root / (run_id + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("inspection_complete", "stopped_in_motor_feedback") else 1


if __name__ == "__main__":
    raise SystemExit(main())
