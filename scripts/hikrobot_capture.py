"""Hikrobot GigE/USB mono camera software-trigger capture (Windows, MVS SDK).

Run with --list first. Camera settings are changed in RAM only, not saved to
UserSet. Mono8 is an initial acquisition format, not an accuracy recommendation.
"""
import argparse
import ctypes as ct
import hashlib
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings
import uuid

DEFAULT_IMPORT = Path(r"D:\download\海康\MVS\Development\Samples\Python\MvImport")


def check(ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation}: MVS error 0x{ret & 0xffffffff:08X}")


def load_sdk(path):
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("This script requires Windows and 64-bit Python.")
    path = Path(path).resolve()
    if not (path / "MvCameraControl_class.py").is_file():
        raise FileNotFoundError(f"MvImport not found: {path}; use --sdk-dir")
    sys.path.insert(0, str(path))
    return importlib.import_module("MvCameraControl_class")


def text_field(value):
    return bytes(value).split(b"\0", 1)[0].decode("utf-8", errors="replace")


def ipv4(value):
    return ".".join(str((int(value) >> shift) & 255) for shift in (24, 16, 8, 0))


def enumerate_devices(sdk, transport="auto"):
    devices = sdk.MV_CC_DEVICE_INFO_LIST()
    masks = {"auto": sdk.MV_GIGE_DEVICE | sdk.MV_USB_DEVICE,
             "gige": sdk.MV_GIGE_DEVICE, "usb": sdk.MV_USB_DEVICE}
    check(sdk.MvCamera.MV_CC_EnumDevices(masks[transport], devices), "EnumDevices")
    descriptions = []
    for index in range(devices.nDeviceNum):
        info = ct.cast(devices.pDeviceInfo[index], ct.POINTER(sdk.MV_CC_DEVICE_INFO)).contents
        description = {"index": index}
        if info.nTLayerType == sdk.MV_GIGE_DEVICE:
            device = info.SpecialInfo.stGigEInfo
            description.update(transport="gige", ip_address=ipv4(device.nCurrentIp),
                               subnet_mask=ipv4(device.nCurrentSubNetMask),
                               gateway=ipv4(device.nDefultGateWay),
                               host_interface_ip=ipv4(device.nNetExport))
        elif info.nTLayerType == sdk.MV_USB_DEVICE:
            device = info.SpecialInfo.stUsb3VInfo
            description.update(transport="usb")
        else:
            raise RuntimeError(f"Unsupported transport at device index {index}")
        description.update(model=text_field(device.chModelName),
                           serial=text_field(device.chSerialNumber))
        descriptions.append(description)
    return devices, descriptions


def enumerate_usb(sdk):
    """Compatibility wrapper for callers that explicitly need USB only."""
    return enumerate_devices(sdk, "usb")


def configure_frame_trigger(cam, sdk):
    """Use FrameStart, or a verified one-frame burst on burst-only cameras."""
    ret = cam.MV_CC_SetEnumValueByString("TriggerSelector", "FrameStart")
    if ret == 0:
        return {"TriggerSelector": "FrameStart"}
    if ret != 0x80000004:
        check(ret, "TriggerSelector FrameStart")
    supported = sdk.MVCC_ENUMVALUE()
    check(cam.MV_CC_GetEnumValue("TriggerSelector", supported), "Read TriggerSelector")
    names = []
    for index in range(supported.nSupportedNum):
        entry = sdk.MVCC_ENUMENTRY()
        entry.nValue = supported.nSupportValue[index]
        check(cam.MV_CC_GetEnumEntrySymbolic("TriggerSelector", entry), "Read trigger symbolic")
        names.append(text_field(entry.chSymbolic))
    if "FrameBurstStart" not in names:
        raise RuntimeError(f"No supported frame trigger: {names}")
    check(cam.MV_CC_SetEnumValueByString("TriggerSelector", "FrameBurstStart"), "Select FrameBurstStart")
    check(cam.MV_CC_SetEnumValueByString("TriggerMode", "Off"), "TriggerMode Off")
    check(cam.MV_CC_SetIntValue("AcquisitionBurstFrameCount", 1), "Single-frame burst")
    count = sdk.MVCC_INTVALUE()
    check(cam.MV_CC_GetIntValue("AcquisitionBurstFrameCount", count), "Read burst count")
    if count.nCurValue != 1:
        raise RuntimeError("Burst trigger must acquire exactly one frame")
    return {"TriggerSelector": "FrameBurstStart", "AcquisitionBurstFrameCount": count.nCurValue}


class TriggerCamera:
    """Single-thread use. Call capture() only after the stage has settled."""

    def __init__(self, sdk, devices, index, exposure_us=5000, gain_db=0, capture_window=None):
        self.sdk, self.devices, self.index = sdk, devices, index
        self.exposure_us, self.gain_db = exposure_us, gain_db
        self.cam = sdk.MvCamera()
        self.created = self.opened = self.grabbing = self.failed = False
        self.last_frame = None
        self.settings = {}
        self.capture_window = capture_window
        self.original_window = None
        self.acquisition_window = None

    def read_window(self):
        values = []
        for key in ("OffsetX", "OffsetY", "Width", "Height"):
            value = self.sdk.MVCC_INTVALUE()
            check(self.cam.MV_CC_GetIntValue(key, value), f"Read {key}")
            values.append(value.nCurValue)
        return tuple(values)

    def read_acquisition_window(self):
        """Record the current window and reported limits without configuring either."""
        nodes = {}
        for key in ('OffsetX', 'OffsetY', 'Width', 'Height'):
            value = self.sdk.MVCC_INTVALUE()
            result = self.cam.MV_CC_GetIntValue(key, value)
            if (result & 0xffffffff) in (0x80000001, 0x80000103, 0x80000106):
                return None  # Some camera models do not expose these GenICam nodes.
            check(result, f'Read {key}')
            nodes[key] = value
        window = [nodes[key].nCurValue for key in ('OffsetX', 'OffsetY', 'Width', 'Height')]
        if min(window[:2]) < 0 or min(window[2:]) <= 0:
            raise RuntimeError('Camera returned an invalid acquisition window')
        limits = [getattr(nodes[key], 'nMax', None) for key in ('Width', 'Height')]
        evidence = {'offset_px': window[:2], 'size_px': window[2:]}
        if all(type(limit) is int and limit >= size for limit, size in zip(limits, window[2:])):
            evidence['max_size_px'] = limits
        return evidence

    def write_window(self, window):
        x, y, width, height = window
        for key, value in (("OffsetX", 0), ("OffsetY", 0), ("Width", width), ("Height", height),
                           ("OffsetX", x), ("OffsetY", y)):
            check(self.cam.MV_CC_SetIntValue(key, value), key)
        if self.read_window() != window:
            raise RuntimeError("Camera acquisition window did not match readback")

    def __enter__(self):
        if not 0 <= self.index < self.devices.nDeviceNum:
            raise ValueError("Invalid device index")
        if not math.isfinite(self.exposure_us) or self.exposure_us <= 0:
            raise ValueError("Exposure must be positive and finite")
        if not math.isfinite(self.gain_db):
            raise ValueError("Gain must be finite")
        try:
            info = ct.cast(self.devices.pDeviceInfo[self.index],
                           ct.POINTER(self.sdk.MV_CC_DEVICE_INFO)).contents
            check(self.cam.MV_CC_CreateHandle(info), "CreateHandle")
            self.created = True
            check(self.cam.MV_CC_OpenDevice(self.sdk.MV_ACCESS_Exclusive, 0), "OpenDevice")
            self.opened = True
            if info.nTLayerType == self.sdk.MV_GIGE_DEVICE:
                packet_size = int(self.cam.MV_CC_GetOptimalPacketSize())
                # Some SDK wrappers expose negative error codes as unsigned values.
                if not 0 < packet_size <= 65535:
                    raise RuntimeError(f"GetOptimalPacketSize failed: 0x{packet_size & 0xffffffff:08X}")
                check(self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size), "GevSCPSPacketSize")
                actual_packet = self.sdk.MVCC_INTVALUE()
                check(self.cam.MV_CC_GetIntValue("GevSCPSPacketSize", actual_packet), "Read GevSCPSPacketSize")
                self.settings["GevSCPSPacketSize"] = actual_packet.nCurValue
            check(self.cam.MV_CC_SetEnumValueByString("AcquisitionMode", "Continuous"), "AcquisitionMode")
            self.settings.update(configure_frame_trigger(self.cam, self.sdk))
            for key, value in [
                               ("TriggerMode", "Off"), ("PixelFormat", "Mono8"),
                               ("ExposureMode", "Timed"), ("ExposureAuto", "Off"),
                               ("GainAuto", "Off"), ("TriggerSource", "Software")]:
                check(self.cam.MV_CC_SetEnumValueByString(key, value), key)
            for key, value in [("ExposureTime", self.exposure_us), ("Gain", self.gain_db)]:
                check(self.cam.MV_CC_SetFloatValue(key, value), key)
                actual = self.sdk.MVCC_FLOATVALUE()
                check(self.cam.MV_CC_GetFloatValue(key, actual), f"Read {key}")
                self.settings[key] = actual.fCurValue
            if self.capture_window is not None:
                self.original_window = self.read_window()
                self.write_window(self.capture_window)
                self.settings["capture_window"] = self.capture_window
            self.acquisition_window = self.read_acquisition_window()
            check(self.cam.MV_CC_SetEnumValueByString("TriggerMode", "On"), "TriggerMode")
            check(self.cam.MV_CC_StartGrabbing(), "StartGrabbing")
            self.grabbing = True
            return self
        except BaseException:
            self.close()
            raise

    def capture(self, timeout_ms=5000):
        if not self.grabbing or self.failed:
            raise RuntimeError("Camera is not ready; reopen after a capture failure")
        frame = self.sdk.MV_FRAME_OUT()
        acquired = False
        try:
            # No pipelined triggers: discard old queued images before this trigger.
            check(self.cam.MV_CC_ClearImageBuffer(), "ClearImageBuffer")
            trigger_time = datetime.now(timezone.utc).isoformat()
            trigger_monotonic_ns = time.monotonic_ns()
            trigger_perf_counter_ns = time.perf_counter_ns()
            check(self.cam.MV_CC_SetCommandValue("TriggerSoftware"), "TriggerSoftware")
            check(self.cam.MV_CC_GetImageBuffer(frame, timeout_ms), "GetImageBuffer")
            received_monotonic_ns = time.monotonic_ns()
            received_perf_counter_ns = time.perf_counter_ns()
            acquired = True
            info = frame.stFrameInfo
            size = info.nWidth * info.nHeight
            if self.capture_window is not None and (info.nWidth, info.nHeight) != self.capture_window[2:]:
                raise RuntimeError("Frame dimensions do not match the configured acquisition window")
            if self.acquisition_window is not None and [info.nWidth, info.nHeight] != self.acquisition_window['size_px']:
                raise RuntimeError('Frame dimensions do not match the acquisition window readback')
            if info.enPixelType != self.sdk.PixelType_Gvsp_Mono8:
                raise RuntimeError("Expected Mono8; packed/color formats are not supported")
            if not frame.pBufAddr or size <= 0 or info.nFrameLen != size:
                raise RuntimeError("Unexpected image layout/length; no image saved")
            if self.last_frame == info.nFrameNum:
                raise RuntimeError("Duplicate frame number; no image saved")
            # Copy before returning the SDK-owned buffer.
            pixels = ct.string_at(frame.pBufAddr, size)
            metadata = {"width": info.nWidth, "height": info.nHeight,
                        "pixel_format": "Mono8", "frame_number": info.nFrameNum,
                        "trigger_sent_utc": trigger_time,
                        "trigger_monotonic_ns": trigger_monotonic_ns,
                        "trigger_perf_counter_ns": trigger_perf_counter_ns,
                        "received_utc": datetime.now(timezone.utc).isoformat(),
                        "received_monotonic_ns": received_monotonic_ns,
                        "received_perf_counter_ns": received_perf_counter_ns,
                        "device_timestamp_ticks": (info.nDevTimeStampHigh << 32) | info.nDevTimeStampLow,
                        "settings_readback": dict(self.settings)}
            if self.acquisition_window is not None:
                metadata['acquisition_window'] = {key: list(value) for key, value in self.acquisition_window.items()}
            self.last_frame = info.nFrameNum
            return pixels, metadata
        except BaseException:
            self.failed = True
            raise
        finally:
            if acquired:
                ret = self.cam.MV_CC_FreeImageBuffer(frame)
                if ret:
                    self.failed = True
                    check(ret, "FreeImageBuffer")

    def close(self):
        errors = []
        for flag, method in [("grabbing", "MV_CC_StopGrabbing"),
                             ("opened", "MV_CC_CloseDevice"),
                             ("created", "MV_CC_DestroyHandle")]:
            if getattr(self, flag):
                if flag == "opened" and self.original_window is not None:
                    try:
                        self.write_window(self.original_window)
                    except Exception as exc:
                        errors.append(f"Could not restore original acquisition window: {exc}")
                    finally:
                        self.original_window = None
                try:
                    check(getattr(self.cam, method)(), method)
                except Exception as exc:
                    errors.append(str(exc))
                finally:
                    setattr(self, flag, False)
        for error in errors:
            warnings.warn(error)
        return errors

    def __exit__(self, *args):
        self.close()


def save_frame(pixels, metadata, filename):
    from PIL import Image
    filename = Path(filename)
    with filename.open("xb") as stream:
        Image.frombytes("L", (metadata["width"], metadata["height"]), pixels).save(stream, "PNG")
    with filename.with_suffix(".json").open("x", encoding="utf-8") as stream:
        metadata["image_sha256"] = hashlib.sha256(filename.read_bytes()).hexdigest()
        json.dump(metadata, stream, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-dir", default=os.environ.get("MVS_IMPORT_DIR", str(DEFAULT_IMPORT)))
    parser.add_argument("--list", action="store_true", help="Enumerate only; do not open camera")
    parser.add_argument("--transport", choices=("auto", "gige", "usb"), default="auto")
    parser.add_argument("--report", type=Path, help="Save enumeration/capture outcome as JSON; must not exist")
    parser.add_argument("--serial", help="Exact camera serial number from --list")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--exposure-us", type=float, default=5000)
    parser.add_argument("--gain-db", type=float, default=0)
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between completed captures")
    parser.add_argument("--buffered", action="store_true", help="Save up to 48 frames after acquisition to avoid disk stalls")
    parser.add_argument("--window", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Temporarily capture a sensor window; restore the original window on close")
    parser.add_argument("--output", type=Path, default=Path("captures"))
    args = parser.parse_args()
    if args.count < 1 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("count must be positive and interval finite/nonnegative")
    if args.buffered and args.count > 48:
        parser.error("--buffered supports at most 48 frames")
    if args.window and (min(args.window[:2]) < 0 or min(args.window[2:]) <= 0 or args.list):
        parser.error("--window requires nonnegative offsets, positive dimensions and capture mode")
    if not args.list and not args.serial:
        parser.error("Use --list, then specify --serial to choose the camera")
    if args.report and args.report.exists():
        parser.error("report path already exists; choose a new path")
    session = None
    if not args.list:
        session = args.output / (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc_") + uuid.uuid4().hex[:8])
        session.mkdir(parents=True, exist_ok=False)
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "transport": args.transport,
              "sdk_dir": str(Path(args.sdk_dir).resolve()), "requested_serial": args.serial,
              "requested_count": 0 if args.list else args.count, "saved_count": 0,
              "status": "started", "devices": [], "session_path": str(session.resolve()) if session else None}
    sdk = None
    initialize = finalize = None
    initialized = False
    try:
        sdk = load_sdk(args.sdk_dir)
        report["sdk_version_raw"] = int(sdk.MvCamera.MV_CC_GetSDKVersion())
        initialize = getattr(sdk.MvCamera, "MV_CC_Initialize", None)
        finalize = getattr(sdk.MvCamera, "MV_CC_Finalize", None)
        if initialize:
            check(initialize(), "Initialize")
            initialized = True
        devices, descriptions = enumerate_devices(sdk, args.transport)
        report["devices"] = descriptions
        print(json.dumps(descriptions, ensure_ascii=False, indent=2))
        if args.list:
            report["status"] = "devices_found" if descriptions else "no_devices"
            return
        matches = [d for d in descriptions if d["serial"] == args.serial]
        if len(matches) != 1:
            raise RuntimeError("Requested camera not found uniquely; check --list, power, network/USB connection and transport")
        from PIL import Image  # Fail before configuring camera if Pillow is missing.
        buffered = []

        def save(pixels, metadata, filename):
            save_frame(pixels, metadata, filename)
            report["saved_count"] += 1
            print(filename.resolve())

        try:
            window = tuple(args.window) if args.window else None
            with TriggerCamera(sdk, devices, matches[0]["index"], args.exposure_us, args.gain_db, window) as camera:
                timeout = max(5000, math.ceil(camera.settings["ExposureTime"] / 1000) + 3000)
                for index in range(args.count):
                    report["attempted_capture_index"] = index
                    pixels, metadata = camera.capture(timeout)
                    metadata.update(camera=matches[0], capture_index=index)
                    filename = session / f"frame_{index:05d}.png"
                    if args.buffered:
                        buffered.append((pixels, metadata, filename))
                    else:
                        save(pixels, metadata, filename)
                    if index + 1 < args.count and args.interval:
                        time.sleep(args.interval)
        finally:
            for frame in buffered:
                save(*frame)
        report["status"] = "capture_completed"
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            if finalize and initialized:
                check(finalize(), "Finalize")
        except Exception as exc:
            report.update(status="failed", finalize_error=str(exc))
            raise
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            for path in ([session / "session.json"] if session else []) + ([args.report] if args.report else []):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
