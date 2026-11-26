"""Append XYZ batches to a private PLY; publish only after finalization by the caller."""
import os
from pathlib import Path

import numpy as np
from .task_control import checkpoint


class StreamingCloud:
    MAX_VERTICES = 100_000_000  # Same capacity supported by the result reader.
    COUNT_WIDTH = 20

    def __init__(self, path, cancel_event=None, on_progress=None):
        self.path = Path(path)
        self.cancel_event, self.on_progress = cancel_event, on_progress
        self.stream = None
        self.count = 0
        self.finalized = False

    def __enter__(self):
        self.stream = self.path.open('xb')
        try:
            self.stream.write(b'ply\nformat ascii 1.0\ncomment reference frame; units millimetres\nelement vertex ')
            self.count_offset = self.stream.tell()
            self.stream.write(b'0' + b' ' * (self.COUNT_WIDTH - 1))
            self.stream.write(b'\nproperty double x\nproperty double y\nproperty double z\nend_header\n')
        except BaseException:
            self.stream.close()
            raise
        return self

    def append(self, points, *, frame_index=0, frame_count=0):
        if self.finalized:
            raise ValueError('点云已完成，不能继续写入')
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('点云批次必须为有限 XYZ 坐标')
        if points.size and np.max(np.abs(points)) > 1e150:
            raise ValueError('点云坐标超出支持的数值范围，请核对几何参数与单位')
        if self.count + len(points) > self.MAX_VERTICES:
            raise ValueError('点云超过当前支持的 100,000,000 个顶点，请分段重建')
        for start in range(0, len(points), 10000):
            checkpoint(self.cancel_event, self.on_progress, frame_index, frame_count, '写入点云')
            block = points[start:start + 10000]
            np.savetxt(self.stream, block, fmt='%.12g')
            self.count += len(block)

    def finalize(self):
        checkpoint(self.cancel_event)
        self.stream.seek(self.count_offset)
        self.stream.write(f'{self.count:<{self.COUNT_WIDTH}d}'.encode('ascii'))
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.finalized = True

    def __exit__(self, *_):
        self.stream.close()
