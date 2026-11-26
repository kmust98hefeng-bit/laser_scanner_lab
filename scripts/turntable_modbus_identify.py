"""Read-only Modbus RTU check for the YX-P100S on a USB-RS485 adapter.

The supplied manual gives factory communication settings only: slave 1,
9600 baud, 8 data bits, no parity, 2 stop bits. It does not define a motion
register map. This script never writes a register and never enables the drive.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import serial


def crc16(payload):
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc & 0xFFFF


def read_request(slave, address, count):
    body = bytes((slave, 0x03, (address >> 8) & 0xFF, address & 0xFF,
                  (count >> 8) & 0xFF, count & 0xFF))
    checksum = crc16(body)
    return body + bytes((checksum & 0xFF, (checksum >> 8) & 0xFF))


def parse_read(request, response):
    if len(response) < 5:
        return {"status": "short", "hex": response.hex()}
    # Some adapters echo the request. Keep the last well-formed candidate.
    echo = response.startswith(request)
    payload = response[len(request):] if echo else response
    if len(payload) < 5:
        return {"status": "short_after_echo", "echo": echo, "hex": response.hex()}
    body, received = payload[:-2], int.from_bytes(payload[-2:], "little")
    if crc16(body) != received:
        return {"status": "bad_crc", "echo": echo, "hex": response.hex()}
    slave, function = body[0], body[1]
    if function & 0x80:
        return {"status": "exception", "slave": slave, "function": function,
                "code": body[2] if len(body) > 2 else None, "echo": echo,
                "hex": payload.hex()}
    if function != 0x03 or len(body) < 3:
        return {"status": "unexpected", "echo": echo, "hex": payload.hex()}
    byte_count = body[2]
    data = body[3:3 + byte_count]
    if len(data) != byte_count or byte_count % 2:
        return {"status": "bad_length", "echo": echo, "hex": payload.hex()}
    values = [int.from_bytes(data[index:index + 2], "big")
              for index in range(0, byte_count, 2)]
    return {"status": "ok", "slave": slave, "values": values, "echo": echo,
            "hex": payload.hex()}


def transact(port, request, timeout, use_rts):
    port.reset_input_buffer()
    if use_rts:
        port.setRTS(True)
        time.sleep(0.002)
    port.write(request)
    port.flush()
    if use_rts:
        time.sleep(0.005)
        port.setRTS(False)
    deadline = time.monotonic() + timeout
    received = bytearray()
    while time.monotonic() < deadline:
        waiting = port.in_waiting
        if waiting:
            received.extend(port.read(waiting))
            deadline = max(deadline, time.monotonic() + 0.03)
        else:
            time.sleep(0.01)
    return bytes(received)


def attempt(port_name, baud, stopbits, address, count, timeout, use_rts):
    request = read_request(1, address, count)
    stop_value = serial.STOPBITS_TWO if stopbits == 2 else serial.STOPBITS_ONE
    with serial.Serial(port_name, baudrate=baud, bytesize=serial.EIGHTBITS,
                       parity=serial.PARITY_NONE, stopbits=stop_value,
                       timeout=0.05, write_timeout=0.5) as port:
        response = transact(port, request, timeout, use_rts)
    parsed = parse_read(request, response)
    parsed.update(baud=baud, stopbits=stopbits, address=address, count=count,
                  use_rts=use_rts, request_hex=request.hex(),
                  response_hex=response.hex())
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = [(9600, 2), (9600, 1), (19200, 2), (38400, 2),
                (57600, 2), (115200, 2), (115200, 1)]
    reads = [(71, 3), (0, 5), (21, 2)]
    report = {
        "schema_version": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "port": args.port,
        "motion_commands_sent": 0,
        "register_writes_sent": 0,
        "attempts": [],
        "matched": None,
    }
    for baud, stopbits in settings:
        for use_rts in (False, True):
            trial = attempt(args.port, baud, stopbits, 71, 3, 0.35, use_rts)
            report["attempts"].append(trial)
            print(json.dumps({key: trial.get(key) for key in
                              ("status", "baud", "stopbits", "use_rts", "values",
                               "response_hex")}), flush=True)
            if trial["status"] in ("ok", "exception"):
                report["matched"] = {"baud": baud, "stopbits": stopbits, "use_rts": use_rts}
                if trial["status"] == "ok":
                    for address, count in reads[1:]:
                        follow = attempt(args.port, baud, stopbits, address, count, 0.35, use_rts)
                        report["attempts"].append(follow)
                        print(json.dumps({key: follow.get(key) for key in
                                          ("status", "address", "values", "response_hex")}),
                              flush=True)
                break
        if report["matched"]:
            break
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print("report", args.output)
    else:
        print(text)


if __name__ == "__main__":
    main()
