"""Read-only identification of the device on the wired Ethernet adapter.

Sends no servo enable, parameter write, homing, or motion command.
Raw frames stay on the selected adapter. Off-subnet addresses are not
contacted through the operating-system route table.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import socket
import struct
import time
from datetime import datetime, timezone
from pathlib import Path


OUR_MAC = bytes.fromhex("906f1802bc56")
OUR_IP = "169.254.132.126"
ADAPTER_HINT = "3F9BED2E-C31B-4057-87E0-17B6C4C5C263"


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", ctypes.c_void_p),
    ]


class PACKET(ctypes.Structure):
    _fields_ = [
        ("hEvent", ctypes.c_void_p),
        ("OverLapped", OVERLAPPED),
        ("Buffer", ctypes.c_void_p),
        ("Length", wintypes.UINT),
        ("ulBytesReceived", wintypes.DWORD),
        ("bIoComplete", wintypes.BOOLEAN),
    ]


def load_packet():
    dll = ctypes.WinDLL(r"C:\Windows\System32\Packet.dll", use_last_error=True)
    dll.PacketOpenAdapter.argtypes = [ctypes.c_char_p]
    dll.PacketOpenAdapter.restype = ctypes.c_void_p
    dll.PacketCloseAdapter.argtypes = [ctypes.c_void_p]
    dll.PacketCloseAdapter.restype = None
    dll.PacketSetHwFilter.argtypes = [ctypes.c_void_p, wintypes.ULONG]
    dll.PacketSetHwFilter.restype = wintypes.BOOLEAN
    dll.PacketSetBuff.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.PacketSetBuff.restype = wintypes.BOOLEAN
    dll.PacketSetReadTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.PacketSetReadTimeout.restype = wintypes.BOOLEAN
    dll.PacketSetMinToCopy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.PacketSetMinToCopy.restype = wintypes.BOOLEAN
    dll.PacketAllocatePacket.argtypes = []
    dll.PacketAllocatePacket.restype = ctypes.POINTER(PACKET)
    dll.PacketInitPacket.argtypes = [ctypes.POINTER(PACKET), ctypes.c_void_p, wintypes.UINT]
    dll.PacketInitPacket.restype = None
    dll.PacketFreePacket.argtypes = [ctypes.POINTER(PACKET)]
    dll.PacketFreePacket.restype = None
    dll.PacketSendPacket.argtypes = [ctypes.c_void_p, ctypes.POINTER(PACKET), wintypes.BOOLEAN]
    dll.PacketSendPacket.restype = wintypes.BOOLEAN
    dll.PacketReceivePacket.argtypes = [ctypes.c_void_p, ctypes.POINTER(PACKET), wintypes.BOOLEAN]
    dll.PacketReceivePacket.restype = wintypes.BOOLEAN
    dll.PacketGetAdapterNames.argtypes = [ctypes.c_char_p, ctypes.POINTER(wintypes.ULONG)]
    dll.PacketGetAdapterNames.restype = wintypes.BOOLEAN
    return dll


def last_error():
    return ctypes.get_last_error()


def adapter_names(dll):
    size = wintypes.ULONG(2048)
    last = 0
    for _ in range(6):
        buf = ctypes.create_string_buffer(size.value)
        if dll.PacketGetAdapterNames(buf, ctypes.byref(size)):
            return buf.raw[: size.value]
        last = last_error()
        if size.value <= len(buf):
            size.value = max(len(buf) * 2, 8192)
    raise RuntimeError(f"PacketGetAdapterNames failed, Win32 error {last}")


def split_names(raw):
    parts = raw.split(b"\x00")
    names, descriptions, which = [], [], "names"
    for part in parts:
        if part == b"":
            if which == "names":
                which = "descriptions"
            else:
                break
            continue
        (names if which == "names" else descriptions).append(part.decode("mbcs", "replace"))
    return list(zip(names, descriptions + [""] * len(names)))


def choose_adapter(pairs):
    for name, description in pairs:
        if ADAPTER_HINT.lower() in name.lower() or "2.5gbe" in description.lower() or "realtek" in description.lower():
            if "vnet" in description.lower() or "vmware" in description.lower() or "wi-fi" in description.lower():
                continue
            if ADAPTER_HINT.lower() in name.lower() or "2.5gbe" in description.lower():
                return name, description
    for name, description in pairs:
        if "realtek" in description.lower() and "vnet" not in description.lower():
            return name, description
    raise RuntimeError(f"Wired adapter not found in {pairs}")


def pad(frame):
    if len(frame) < 60:
        return frame + b"\x00" * (60 - len(frame))
    return frame


def arp_request(target_ip):
    eth = b"\xff" * 6 + OUR_MAC + struct.pack(">H", 0x0806)
    arp = struct.pack(">HHBBH", 1, 0x0800, 6, 4, 1)
    arp += OUR_MAC + socket.inet_aton(OUR_IP) + b"\x00" * 6 + socket.inet_aton(target_ip)
    return pad(eth + arp)


def ecat_broadcast_read(ado, length):
    ec_len = 10 + length + 2
    header = struct.pack("<H", ec_len | (1 << 12))
    dlength = length | (1 << 15)
    datagram = struct.pack("<BBHHH", 0x07, 1, 0, ado, dlength)
    datagram += struct.pack("<H", 0) + (b"\x00" * length) + struct.pack("<H", 0)
    eth = b"\xff" * 6 + OUR_MAC + struct.pack(">H", 0x88A4)
    return pad(eth + header + datagram)


def profinet_identify():
    dst = bytes.fromhex("010ecf000000")
    block = bytes([0xFF, 0xFF, 0x00, 0x00])
    body = struct.pack(">H", 0xFEFE) + bytes([0x05, 0x00])
    body += struct.pack(">I", 1) + struct.pack(">HH", 1, len(block)) + block
    eth = dst + OUR_MAC + struct.pack(">H", 0x8892)
    return pad(eth + body)


def parse_frames(blob):
    frames, offset, discarded = [], 0, 0
    while offset + 18 <= len(blob):
        _sec, _usec, caplen, _datalen, hdrlen = struct.unpack_from("<iiIIH", blob, offset)
        if not 16 <= hdrlen <= 64 or caplen > 2000 or offset + hdrlen + caplen > len(blob) + 4:
            discarded += 1
            break
        start = offset + hdrlen
        frames.append(blob[start : start + caplen])
        offset = (start + caplen + 3) & ~3
    return frames, discarded


def summarize(frame):
    if len(frame) < 14:
        return {"len": len(frame)}
    src = frame[6:12]
    ethertype = struct.unpack(">H", frame[12:14])[0]
    item = {
        "src": src.hex(":"),
        "ethertype": f"0x{ethertype:04x}",
        "len": len(frame),
    }
    if ethertype == 0x0806 and len(frame) >= 42:
        oper = struct.unpack(">H", frame[20:22])[0]
        item.update(
            kind="arp",
            oper=oper,
            spa=socket.inet_ntoa(frame[28:32]),
            sha=frame[22:28].hex(":"),
            tpa=socket.inet_ntoa(frame[38:42]),
        )
    elif ethertype == 0x0800 and len(frame) >= 34:
        item.update(kind="ipv4", src_ip=socket.inet_ntoa(frame[26:30]), dst_ip=socket.inet_ntoa(frame[30:34]), proto=frame[23])
    elif ethertype == 0x88A4:
        item["kind"] = "ethercat"
        if len(frame) >= 30:
            item["wkc_tail"] = frame[-8:].hex()
    elif ethertype == 0x8892:
        item["kind"] = "profinet"
    else:
        item["kind"] = "other"
        item["head"] = frame[:32].hex()
    return item


class Capture:
    def __init__(self, dll, adapter):
        self.dll = dll
        self.adapter = adapter
        self.recv_buf = ctypes.create_string_buffer(1024 * 1024)
        self.recv_packet = dll.PacketAllocatePacket()
        dll.PacketInitPacket(self.recv_packet, ctypes.cast(self.recv_buf, ctypes.c_void_p), len(self.recv_buf))
        self.send_packet = dll.PacketAllocatePacket()
        self._send_keepalive = []

    def send(self, frame):
        buf = ctypes.create_string_buffer(frame)
        self._send_keepalive.append(buf)
        if len(self._send_keepalive) > 8:
            self._send_keepalive.pop(0)
        self.dll.PacketInitPacket(self.send_packet, ctypes.cast(buf, ctypes.c_void_p), len(frame))
        ok = self.dll.PacketSendPacket(self.adapter, self.send_packet, True)
        if not ok:
            raise RuntimeError(f"PacketSendPacket failed, Win32 error {last_error()}")

    def drain(self, seconds):
        found, discarded, raw_hits = [], 0, 0
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.recv_packet.contents.ulBytesReceived = 0
            ok = self.dll.PacketReceivePacket(self.adapter, self.recv_packet, True)
            received = int(self.recv_packet.contents.ulBytesReceived or 0)
            if not ok or received <= 0:
                continue
            raw_hits += 1
            blob = bytes(self.recv_buf[:received])
            frames, bad = parse_frames(blob)
            discarded += bad
            if bad and not frames:
                found.append({"kind": "unparsed", "received": received, "head": blob[:48].hex()})
            for frame in frames:
                if len(frame) >= 12 and frame[6:12] == OUR_MAC:
                    continue
                found.append(summarize(frame))
        return found, {"receive_calls_with_bytes": raw_hits, "parse_discards": discarded}


def subnet_hosts(prefix, count=254):
    return [f"{prefix}.{host}" for host in range(1, count + 1)]


def interesting_targets():
    singles = [
        "192.168.0.1", "192.168.0.2", "192.168.0.10", "192.168.0.20", "192.168.0.88",
        "192.168.0.100", "192.168.0.101", "192.168.0.200", "192.168.0.253",
        "192.168.1.1", "192.168.1.2", "192.168.1.10", "192.168.1.20", "192.168.1.88",
        "192.168.1.100", "192.168.1.101", "192.168.1.200", "192.168.1.253",
        "192.168.2.1", "192.168.10.1", "192.168.10.10", "192.168.100.1",
        "10.0.0.1", "10.10.10.10", "172.16.0.1", "169.254.87.70", "169.254.1.1",
    ]
    seen, ordered = set(), []
    for ip in singles:
        if ip not in seen:
            ordered.append(ip)
            seen.add(ip)
    return ordered


def udp_discoveries():
    payloads = [
        ("eip-list-identity", 44818, struct.pack("<HHII8sI", 0x0063, 0, 0, 0, b"\x00" * 8, 0)),
        ("gvcp-discovery", 3956, struct.pack(">BBHHH", 0x42, 0x11, 0x0002, 0, 1)),
        ("usr-search", 48899, b"www.usr.cn"),
        ("hiflying-search", 48899, b"HF-A11ASSISTHREAD"),
    ]
    replies = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind((OUR_IP, 0))
        sock.settimeout(0.4)
        for name, port, payload in payloads:
            sock.sendto(payload, ("255.255.255.255", port))
            deadline = time.monotonic() + 0.8
            while time.monotonic() < deadline:
                try:
                    data, addr = sock.recvfrom(2048)
                except socket.timeout:
                    break
                replies.append({"probe": name, "from": addr[0], "port": addr[1], "len": len(data), "head": data[:48].hex()})
    finally:
        sock.close()
    return replies


def probe(capture, report):
    passive, passive_meta = capture.drain(2.0)
    report["passive_frames"] = passive[:30]
    report["passive_meta"] = passive_meta
    if passive:
        return "passive-peer"

    for name, frame in (
        ("ethercat-brd-type", ecat_broadcast_read(0x0000, 16)),
        ("ethercat-brd-al-status", ecat_broadcast_read(0x0130, 2)),
        ("profinet-identify", profinet_identify()),
    ):
        capture.send(frame)
        found, meta = capture.drain(0.6)
        report["protocol_probes"].append({"name": name, "frames": found[:20], "meta": meta})
        if found:
            return name

    report["udp_replies"] = udp_discoveries()
    found, meta = capture.drain(0.5)
    report["after_udp_frames"] = found[:20]
    report["after_udp_meta"] = meta
    if report["udp_replies"] or found:
        return "udp"

    targets = interesting_targets()
    peers = arp_sweep(capture, targets, pause=0.03)
    report["quick_arp_peers"] = peers
    report["quick_arp_count"] = len(targets)
    if peers:
        return "quick-arp"

    ranges = [
        "192.168.0", "192.168.1", "192.168.2", "192.168.3", "192.168.4",
        "192.168.5", "192.168.6", "192.168.8", "192.168.10", "192.168.11",
        "192.168.18", "192.168.100", "10.0.0", "10.1.0", "10.10.10", "172.16.0",
    ]
    hosts = []
    for prefix in ranges:
        hosts.extend(subnet_hosts(prefix))
    for third in range(256):
        for host in range(1, 255):
            ip = f"169.254.{third}.{host}"
            if ip != OUR_IP:
                hosts.append(ip)
    peers = arp_sweep(capture, hosts, pause=0.0)
    report["sweep_arp_peers"] = peers
    report["sweep_arp_count"] = len(hosts)
    if peers:
        return "sweep-arp"
    trailing, trailing_meta = capture.drain(8.0)
    report["trailing_listen_frames"] = trailing[:20]
    report["trailing_listen_meta"] = trailing_meta
    if trailing:
        return "trailing-listen"
    return "no-peer"


def arp_sweep(capture, hosts, pause):
    peers = []
    batch = 64
    for start in range(0, len(hosts), batch):
        chunk = hosts[start : start + batch]
        for ip in chunk:
            capture.send(arp_request(ip))
        if pause:
            time.sleep(pause)
        found, _meta = capture.drain(0.12 if pause else 0.05)
        for item in found:
            if item.get("kind") == "arp" and item.get("oper") == 2:
                peers.append(item)
            elif item.get("src") and item.get("src") != OUR_MAC.hex(":"):
                peers.append(item)
        if peers:
            break
        if start and start % 2048 == 0:
            print(f"arp_progress {start}/{len(hosts)}", flush=True)
    return peers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dll = load_packet()
    pairs = split_names(adapter_names(dll))
    name, description = choose_adapter(pairs)
    adapter = dll.PacketOpenAdapter(name.encode("mbcs"))
    if not adapter:
        raise RuntimeError(f"PacketOpenAdapter failed for {name}, Win32 error {last_error()}")
    report = {
        "schema_version": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "adapter": {"name": name, "description": description},
        "adapters_seen": [{"name": item[0], "description": item[1]} for item in pairs],
        "motion_commands_sent": 0,
        "register_writes_sent": 0,
        "protocol_probes": [],
        "result": None,
    }
    try:
        if not dll.PacketSetHwFilter(adapter, 0x00000020):
            raise RuntimeError(f"PacketSetHwFilter failed, Win32 error {last_error()}")
        dll.PacketSetBuff(adapter, 1024 * 1024)
        dll.PacketSetMinToCopy(adapter, 1)
        dll.PacketSetReadTimeout(adapter, 50)
        report["result"] = probe(Capture(dll, adapter), report)
    finally:
        dll.PacketCloseAdapter(adapter)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
