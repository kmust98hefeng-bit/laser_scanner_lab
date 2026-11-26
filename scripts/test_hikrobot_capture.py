"""Offline transport and capture-failure checks; no camera or SDK required."""
import ctypes as ct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import hikrobot_capture as capture


class GigeInfo(ct.Structure):
    _fields_ = [("chModelName", ct.c_char * 32), ("chSerialNumber", ct.c_char * 16),
                ("nCurrentIp", ct.c_uint), ("nCurrentSubNetMask", ct.c_uint),
                ("nDefultGateWay", ct.c_uint), ("nNetExport", ct.c_uint)]


class UsbInfo(ct.Structure):
    _fields_ = [("chModelName", ct.c_char * 32), ("chSerialNumber", ct.c_char * 16)]


class SpecialInfo(ct.Union):
    _fields_ = [("stGigEInfo", GigeInfo), ("stUsb3VInfo", UsbInfo)]


class DeviceInfo(ct.Structure):
    _fields_ = [("nTLayerType", ct.c_uint), ("SpecialInfo", SpecialInfo)]


def fake_sdk():
    gige = DeviceInfo(nTLayerType=1)
    gige.SpecialInfo.stGigEInfo = GigeInfo(b"mono_gige", b"G001", 0xC0A80A02,
                                         0xFFFFFF00, 0, 0xC0A80A01)
    usb = DeviceInfo(nTLayerType=4)
    usb.SpecialInfo.stUsb3VInfo = UsbInfo(b"mono_usb", b"U001")
    state = SimpleNamespace(mask=None, freed=0, closed=[], packet_result=1500,
                            packet_set=None, frame_number=1, pixel_type=8,
                            window=(0, 0, 2, 2), window_limits=(2, 2), window_error=0)
    pixels = ct.create_string_buffer(b"\x00\x40\x80\xff")

    class Camera:
        @staticmethod
        def MV_CC_EnumDevices(mask, devices):
            state.mask = mask
            selected = [d for d in (gige, usb) if d.nTLayerType & mask]
            devices.pDeviceInfo = [ct.pointer(d) for d in selected]
            devices.nDeviceNum = len(selected)
            return 0

        def MV_CC_CreateHandle(self, info): return 0
        def MV_CC_OpenDevice(self, access, flags): return 0
        def MV_CC_GetOptimalPacketSize(self): return state.packet_result
        def MV_CC_SetIntValue(self, key, value):
            state.packet_set = value
            return 0
        def MV_CC_GetIntValue(self, key, value):
            if key in ('OffsetX', 'OffsetY', 'Width', 'Height'):
                index = ('OffsetX', 'OffsetY', 'Width', 'Height').index(key)
                if state.window_error:
                    return state.window_error
                value.nCurValue = state.window[index]
                if index >= 2:
                    value.nMax = state.window_limits[index - 2]
                return 0
            value.nCurValue = state.packet_set
            return 0
        def MV_CC_SetEnumValueByString(self, key, value): return 0
        def MV_CC_SetFloatValue(self, key, value): return 0
        def MV_CC_GetFloatValue(self, key, value):
            value.fCurValue = 5000 if key == "ExposureTime" else 0
            return 0
        def MV_CC_StartGrabbing(self): return 0
        def MV_CC_ClearImageBuffer(self): return 0
        def MV_CC_SetCommandValue(self, key): return 0
        def MV_CC_GetImageBuffer(self, frame, timeout):
            frame.pBufAddr = ct.addressof(pixels)
            frame.stFrameInfo = SimpleNamespace(nWidth=2, nHeight=2, nFrameLen=4,
                enPixelType=state.pixel_type, nFrameNum=state.frame_number,
                nDevTimeStampHigh=1, nDevTimeStampLow=2)
            return 0
        def MV_CC_FreeImageBuffer(self, frame):
            state.freed += 1
            return 0
        def MV_CC_StopGrabbing(self):
            state.closed.append("stop")
            return 0
        def MV_CC_CloseDevice(self):
            state.closed.append("close")
            return 0
        def MV_CC_DestroyHandle(self):
            state.closed.append("destroy")
            return 0

    sdk = SimpleNamespace(MvCamera=Camera, MV_GIGE_DEVICE=1, MV_USB_DEVICE=4,
        MV_CC_DEVICE_INFO=DeviceInfo, MV_CC_DEVICE_INFO_LIST=SimpleNamespace,
        MVCC_INTVALUE=SimpleNamespace, MVCC_FLOATVALUE=SimpleNamespace,
        MV_FRAME_OUT=SimpleNamespace, MV_ACCESS_Exclusive=1, PixelType_Gvsp_Mono8=8)
    return sdk, state


class CameraChecks(unittest.TestCase):
    def test_burst_only_camera_uses_one_frame_per_trigger(self):
        sdk, state = fake_sdk()
        sdk.MVCC_ENUMVALUE = SimpleNamespace
        sdk.MVCC_ENUMENTRY = SimpleNamespace
        camera = sdk.MvCamera()
        calls = []
        def set_enum(key, value):
            calls.append((key, value))
            return 0x80000004 if value == "FrameStart" else 0
        def get_enum(key, value):
            value.nSupportedNum, value.nSupportValue = 1, [6]
            return 0
        def symbolic(key, value):
            value.chSymbolic = b"FrameBurstStart"
            return 0
        camera.MV_CC_SetEnumValueByString = set_enum
        camera.MV_CC_GetEnumValue = get_enum
        camera.MV_CC_GetEnumEntrySymbolic = symbolic
        settings = capture.configure_frame_trigger(camera, sdk)
        self.assertEqual(settings, {"TriggerSelector": "FrameBurstStart", "AcquisitionBurstFrameCount": 1})
        self.assertEqual(state.packet_set, 1)
        self.assertIn(("TriggerMode", "Off"), calls)

    def test_burst_readback_must_be_one(self):
        sdk, _ = fake_sdk()
        sdk.MVCC_ENUMVALUE = SimpleNamespace
        sdk.MVCC_ENUMENTRY = SimpleNamespace
        camera = sdk.MvCamera()
        camera.MV_CC_SetEnumValueByString = lambda key, value: 0x80000004 if value == "FrameStart" else 0
        def get_enum(key, value):
            value.nSupportedNum, value.nSupportValue = 1, [6]
            return 0
        def symbolic(key, value):
            value.chSymbolic = b"FrameBurstStart"
            return 0
        def get_count(key, value):
            value.nCurValue = 2
            return 0
        camera.MV_CC_GetEnumValue = get_enum
        camera.MV_CC_GetEnumEntrySymbolic = symbolic
        camera.MV_CC_GetIntValue = get_count
        with self.assertRaisesRegex(RuntimeError, "exactly one frame"):
            capture.configure_frame_trigger(camera, sdk)

    def test_mixed_transport_identity_and_ip(self):
        sdk, state = fake_sdk()
        _, devices = capture.enumerate_devices(sdk)
        self.assertEqual(state.mask, 5)
        self.assertEqual([d["serial"] for d in devices], ["G001", "U001"])
        self.assertEqual(devices[0]["ip_address"], "192.168.10.2")
        self.assertEqual(devices[0]["host_interface_ip"], "192.168.10.1")
        self.assertEqual(capture.enumerate_devices(sdk, "gige")[1][0]["transport"], "gige")
        self.assertEqual(len(capture.enumerate_usb(sdk)[1]), 1)

    def test_unsigned_packet_error_closes_handle(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_devices(sdk, "gige")
        state.packet_result = 0x80000001
        with self.assertRaisesRegex(RuntimeError, "GetOptimalPacketSize"):
            with capture.TriggerCamera(sdk, devices, 0):
                self.fail("Must not start grabbing after packet negotiation failure")
        self.assertIsNone(state.packet_set)
        self.assertEqual(state.closed, ["close", "destroy"])

    def test_trigger_copy_duplicate_and_failure_latch(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_devices(sdk, "gige")
        with capture.TriggerCamera(sdk, devices, 0) as camera:
            pixels, metadata = camera.capture()
            self.assertEqual(pixels, b"\x00\x40\x80\xff")
            self.assertEqual(metadata["settings_readback"]["GevSCPSPacketSize"], 1500)
            self.assertEqual(state.freed, 1)
            with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                camera.capture()
            self.assertEqual(state.freed, 2)
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                camera.capture()
        self.assertEqual(state.closed, ["stop", "close", "destroy"])

    def test_wrong_pixel_format_releases_buffer(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_usb(sdk)
        state.pixel_type = 99
        with capture.TriggerCamera(sdk, devices, 0) as camera:
            with self.assertRaisesRegex(RuntimeError, "Expected Mono8"):
                camera.capture()
            self.assertTrue(camera.failed)
        self.assertEqual(state.freed, 1)
        self.assertIsNone(state.packet_set)

    def test_existing_window_is_recorded_without_sensor_window_writes(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_usb(sdk)
        state.window = (12, 8, 2, 2)
        state.window_limits = (2448, 2048)
        with capture.TriggerCamera(sdk, devices, 0) as camera:
            _, metadata = camera.capture()
            self.assertEqual(metadata['acquisition_window'], dict(
                offset_px=[12, 8], size_px=[2, 2], max_size_px=[2448, 2048]))
            self.assertIsNone(state.packet_set)

    def test_unavailable_window_nodes_are_distinguished_from_read_failure(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_usb(sdk)
        state.window_error = 0x80000106
        with capture.TriggerCamera(sdk, devices, 0) as camera:
            self.assertNotIn('acquisition_window', camera.capture()[1])
        state.window_error = 0x80000107
        with self.assertRaisesRegex(RuntimeError, 'Read OffsetX'):
            with capture.TriggerCamera(sdk, devices, 0):
                self.fail('Read timeout must abort connection')
        self.assertEqual(state.closed[-2:], ['close', 'destroy'])

    def test_frame_dimensions_must_match_window_readback(self):
        sdk, state = fake_sdk()
        devices, _ = capture.enumerate_usb(sdk)
        state.window = (0, 0, 2, 1)
        with capture.TriggerCamera(sdk, devices, 0) as camera:
            with self.assertRaisesRegex(RuntimeError, 'acquisition window readback'):
                camera.capture()
            self.assertTrue(camera.failed)
        self.assertEqual(state.freed, 1)

    def test_raw_save_hash_and_no_overwrite(self):
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            capture.save_frame(b"\x00\x40\x80\xff", {"width": 2, "height": 2}, path)
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["image_sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                capture.save_frame(b"\x00" * 4, {"width": 2, "height": 2}, path)


if __name__ == "__main__":
    unittest.main()
