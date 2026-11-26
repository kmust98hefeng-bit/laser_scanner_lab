"""Camera event timestamps and QPC latch brackets; no motor access."""
import ctypes as ct
import json
from pathlib import Path
import time

from hikrobot_capture import check


class ExposureClock:
    def __init__(self, camera):
        self.camera = camera
        self.cam, self.sdk = camera.cam, camera.sdk
        self.events, self.latches, self.restores = [], [], []
        self.callback = None

    def integer(self, key):
        value = self.sdk.MVCC_INTVALUE_EX()
        check(self.cam.MV_CC_GetIntValueEx(key, value), key)
        return value.nCurValue

    def enum(self, key):
        value = self.sdk.MVCC_ENUMVALUE()
        check(self.cam.MV_CC_GetEnumValue(key, value), key)
        return value.nCurValue

    def export_xml(self, path):
        buffer = (ct.c_ubyte * (4 * 1024 * 1024))()
        length = ct.c_uint()
        check(self.cam.MV_XML_GetGenICamXML(buffer, len(buffer), length), 'GetGenICamXML')
        Path(path).write_bytes(bytes(buffer[:length.value]))

    def open(self):
        self.frequency_hz = self.integer('GevTimestampTickFrequency')
        if self.frequency_hz <= 0:
            raise RuntimeError('Invalid timestamp frequency')
        self.original_selector = self.enum('EventSelector')
        callback_type = ct.WINFUNCTYPE(None, ct.POINTER(self.sdk.MV_EVENT_OUT_INFO), ct.c_void_p)

        def callback(pointer, user):
            info = pointer.contents
            self.events.append({'name': bytes(info.EventName).split(b'\0')[0].decode('ascii'),
                'block_id': (info.nBlockIdHigh << 32) | info.nBlockIdLow,
                'ticks': (info.nTimestampHigh << 32) | info.nTimestampLow,
                'callback_qpc_ns': time.perf_counter_ns(), 'event_id': info.nEventID})

        self.callback = callback_type(callback)
        for name in ('ExposureStart', 'ExposureEnd'):
            check(self.cam.MV_CC_SetEnumValueByString('EventSelector', name), name)
            previous = self.enum('EventNotification')
            self.restores.append((name, previous))
            check(self.cam.MV_CC_RegisterEventCallBackEx(name, self.callback, None), 'Register ' + name)
            check(self.cam.MV_CC_SetEnumValueByString('EventNotification', 'On'), 'Enable ' + name)
        return self

    def latch(self):
        start = time.perf_counter_ns()
        check(self.cam.MV_CC_SetCommandValue('GevTimestampControlLatch'), 'Latch timestamp')
        end = time.perf_counter_ns()
        ticks = self.integer('GevTimestampValue')
        record = {'ticks': ticks, 'command_start_qpc_ns': start, 'command_end_qpc_ns': end,
                  'value_read_end_qpc_ns': time.perf_counter_ns()}
        self.latches.append(record)
        return record

    def close(self):
        errors = []
        for name, previous in reversed(self.restores):
            try:
                check(self.cam.MV_CC_SetEnumValueByString('EventSelector', name), name)
                check(self.cam.MV_CC_SetEnumValue('EventNotification', previous), 'Restore notification')
            except Exception as exc:
                errors.append(str(exc))
        if hasattr(self, 'original_selector'):
            check(self.cam.MV_CC_SetEnumValue('EventSelector', self.original_selector), 'Restore selector')
        if errors:
            raise RuntimeError('; '.join(errors))

    def data(self):
        return {'frequency_hz': self.frequency_hz, 'latches': self.latches, 'events': self.events,
                'method': 'Camera ExposureStart/End events and timestamp latch QPC command brackets; no timestamp reset or PTP configuration'}


def main():
    from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, enumerate_devices, load_sdk, save_frame
    from scanner_app.core import ROOT, run_id
    output = ROOT / 'results/camera' / (run_id() + '_exposure_clock_probe')
    output.mkdir(parents=True)
    sdk = load_sdk(DEFAULT_IMPORT)
    initialize = getattr(sdk.MvCamera, 'MV_CC_Initialize', None)
    if initialize:
        check(initialize(), 'Initialize')
    report = {'status': 'started', 'motor_access': False}
    print(output, flush=True)
    try:
        devices, descriptions = enumerate_devices(sdk, 'gige')
        matches = [d for d in descriptions if d['serial'] == 'DB3020797']
        if len(matches) != 1:
            raise RuntimeError('Calibrated camera not uniquely found')
        with TriggerCamera(sdk, devices, matches[0]['index'], 8000, 0) as camera:
            clock = ExposureClock(camera)
            clock.export_xml(output / 'camera.xml')
            try:
                clock.open()
                frames = []
                for index in range(12):
                    for _ in range(3):
                        clock.latch()
                    pixels, meta = camera.capture(1500)
                    frames.append(meta)
                    if index == 0:
                        save_frame(pixels, meta, output / 'static_frame.png')
                    time.sleep(.02)
                report.update(status='complete', frames=frames, clock=clock.data())
            finally:
                clock.close()
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
    finally:
        finalize = getattr(sdk.MvCamera, 'MV_CC_Finalize', None)
        if finalize and initialize:
            check(finalize(), 'Finalize')
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:report.get(k) for k in ('status','error')}), flush=True)


if __name__ == '__main__':
    main()
