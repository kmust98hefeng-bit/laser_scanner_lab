"""Paired Mono8 cameras, operated only on the workbench camera thread."""
from contextlib import ExitStack
import re
import time

import numpy as np

from hikrobot_capture import TriggerCamera, enumerate_devices


class StereoRig:
    DEMO_SERIALS = ('DEMO-STEREO-A', 'DEMO-STEREO-B')

    def __init__(self, worker):
        self.worker = worker
        self.stack = None
        self.devices = []
        self.number = 0

    def search(self, sdk_path=None):
        if self.worker.demo:
            return [dict(serial=s, model='模拟黑白相机') for s in self.DEMO_SERIALS]
        return self.worker.enumerate(sdk_path)

    def connect(self, serials, exposure, sdk_path=None):
        if self.stack is not None:
            raise ValueError('双目相机已连接')
        if len(serials) != 2 or len(set(serials)) != 2 or not all(
                re.fullmatch(r'[a-zA-Z0-9_-]+', s) for s in serials):
            raise ValueError('请选择两台不同序列号的相机')
        if self.worker.connected and not self.worker.demo:
            raise ValueError('请先在设备工作台断开单目相机')
        exposure, gain = self.worker.validate_parameters(exposure, 0)
        with ExitStack() as stack:
            if self.worker.demo:
                descriptions = self.search()
            else:
                if self.worker.device_lease:
                    self.worker.device_lease.acquire('stereo')
                    stack.callback(self.worker.device_lease.release, 'stereo')
                self.worker.sdk_ready(sdk_path)
                devices, descriptions = enumerate_devices(self.worker.sdk)
            handles = []
            for serial in serials:
                matches = [d for d in descriptions if d['serial'] == serial]
                if len(matches) != 1:
                    raise ValueError(f'设备未找到或序列号重复：{serial}')
                d = matches[0]
                camera = None
                if not self.worker.demo:
                    camera = TriggerCamera(self.worker.sdk, devices, d['index'], exposure, gain)
                    camera.__enter__()
                    stack.callback(self._release_camera, camera)
                handles.append((d, camera))
            self.devices = handles
            self.stack = stack.pop_all()
            self.number = 0
        self.worker.emit_state()
        return serials

    @staticmethod
    def _release_camera(camera):
        errors = camera.close()
        if errors:
            raise RuntimeError('；'.join(errors))

    def close(self):
        stack, self.stack = self.stack, None
        self.devices = []
        if stack:
            try:
                stack.close()
            finally:
                self.worker.emit_state()

    def read(self):
        if self.stack is None:
            raise ValueError('请先连接双目相机')
        self.number += 1
        result = []
        try:
            for description, camera in self.devices:
                if camera is None:
                    trigger = time.monotonic_ns()
                    image = np.full((480, 640), 115, dtype=np.uint8)
                    y, x = np.indices((270, 360))
                    left = 140 if description['serial'] == self.DEMO_SERIALS[0] else 115
                    image[105:375, left:left+360] = 30 + ((x // 30 + y // 30) % 2) * 195
                    meta = dict(height=480, width=640, pixel_format='Mono8', frame_number=self.number,
                                trigger_monotonic_ns=trigger,
                                acquisition_window=dict(offset_px=[0, 0], size_px=[640, 480]))
                else:
                    pixels, meta = camera.capture()
                    image = np.frombuffer(pixels, np.uint8).reshape(meta['height'], meta['width'])
                result.append((image, dict(meta, camera=description,
                                           source='demo' if camera is None else 'hardware')))
        except Exception:
            self.close()
            raise
        return result

