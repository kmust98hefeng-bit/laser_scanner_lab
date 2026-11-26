"""Bounded, read-only P100S Modbus snapshot. No enable or motion writes.

Use D:/annaconda/python.exe on this host (pyserial is installed there).
PA-number/address correspondence outside 71-73 remains a readback hypothesis;
successful reads do not establish write addresses or write persistence rules.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from turntable_modbus_identify import crc16, read_request


def validate_reply(request, reply):
    """Reject wrong slave/function/count, extra bytes, echo, and CRC failures."""
    expected_count = int.from_bytes(request[4:6], "big")
    if reply.startswith(request):
        reply = reply[len(request):]
    if len(reply) < 5:
        raise ValueError(f"No complete reply: {reply.hex()}")
    if crc16(reply[:-2]) != int.from_bytes(reply[-2:], "little"):
        raise ValueError(f"Reply CRC mismatch: {reply.hex()}")
    if reply[0] != request[0]:
        raise ValueError("Reply slave does not match request")
    if reply[1] == 0x83 and len(reply) == 5:
        raise ValueError(f"Drive returned Modbus exception {reply[2]}")
    if reply[1] != 3:
        raise ValueError("Reply function is not Read Holding Registers")
    if reply[2] != expected_count * 2 or len(reply) != 5 + expected_count * 2:
        raise ValueError("Reply count/length does not match request")
    return [int.from_bytes(reply[i:i + 2], "big")
            for i in range(3, len(reply) - 2, 2)]


def snapshot(port_name=None):
    import serial
    import serial.tools.list_ports

    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "started", "register_writes_sent": 0,
        "motion_commands_sent": 0, "reads": [],
        "mapping_status": "Read-only observations; no motion write map verified",
    }
    try:
        ports = list(serial.tools.list_ports.comports())
        report["available_ports"] = [
            {"port": p.device, "description": p.description, "vid": p.vid, "pid": p.pid}
            for p in ports]
        if not port_name:
            matches = [p.device for p in ports if p.vid == 0x1A86 and p.pid == 0x7523]
            if len(matches) != 1:
                raise RuntimeError("Expected one CH340 adapter; specify --port")
            port_name = matches[0]
        report["port"] = port_name
        # Keep one handle; no silent reconnection to a changed COM port.
        with serial.Serial(port_name, 9600, bytesize=8, parity="N", stopbits=2,
                           timeout=0.05, write_timeout=0.5) as port:
            for address, count in [(71, 3), (0, 5), (20, 4), (53, 2), (104, 1), (71, 3)]:
                request = read_request(1, address, count)
                row = {"address": address, "count": count, "request_hex": request.hex()}
                report["reads"].append(row)
                port.reset_input_buffer()
                if port.write(request) != len(request):
                    raise RuntimeError("Incomplete serial write")
                port.flush()
                received = bytearray()
                deadline = time.monotonic() + 0.8
                while time.monotonic() < deadline:
                    received.extend(port.read(min(max(port.in_waiting, 1), 4096)))
                row["response_hex"] = bytes(received).hex()
                row["values"] = validate_reply(request, bytes(received))
                time.sleep(0.1)
        report["status"] = "readback_complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Omit to select exactly one CH340 adapter")
    parser.add_argument("--output-root", type=Path, default=Path("results/turntable_modbus"))
    args = parser.parse_args()
    report = snapshot(args.port)
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    path = args.output_root / (run_id + "_readback.json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {path.resolve()}")
    return 0 if report["status"] == "readback_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
