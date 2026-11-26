"""Bounded camera recording for the torque probe. No drive access."""
from collections import deque
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import shutil
import threading
import time

from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check as sdk_check
from hikrobot_capture import enumerate_devices, load_sdk, save_frame


class TorqueCameraCapture:
    SERIAL = 'DB3020797'
    WINDOW = (704, 320, 1024, 1408)
    EXPOSURE_US = 8000
    MAX_FRAMES = 128
    STALE_S = .25
    FRAME_PERIOD_S = 0

    def __init__(self, session: Path):
        self.session = Path(session)
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._failure = None
        self._timestamps = []
        self._recent_frames = deque(maxlen=16)
        self._last_received = None
        self._post_stop = None

    def __enter__(self):
        importlib.import_module('PIL.Image')
        self.session.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(self.session).free < self.MAX_FRAMES * (self.WINDOW[2] * self.WINDOW[3] + 65536):
            raise RuntimeError('Insufficient space to save the bounded torque camera sequence')
        self._thread = threading.Thread(target=self._record, name='torque-camera', daemon=True)
        self._thread.start()
        try:
            self._wait_for_frames(lambda: len(self._timestamps) >= 8, 8)
            self.check()
        except BaseException:
            self._stop.set()
            self._thread.join(timeout=3)
            raise
        return self

    def check(self):
        """Check frame freshness without waiting for the SDK or the filesystem."""
        with self._changed:
            self._raise_failure()
            if (self._last_received is None or
                    time.monotonic_ns() - self._last_received > self.STALE_S * 1e9):
                raise RuntimeError('Torque camera frames are stale')

    def mark_post_stop(self):
        """Record four frames triggered after the caller confirms disable."""
        with self._changed:
            if self._post_stop is not None:
                raise RuntimeError('Post-stop capture was already requested')
            self._post_stop = time.monotonic_ns()
        self._wait_for_frames(lambda: sum(t > self._post_stop for t in self._timestamps) >= 4, 1.5)
        self._stop.set()

    def recent_frames(self):
        """Return references to the most recent immutable pixel buffers and sidecars."""
        with self._changed:
            self._raise_failure()
            return tuple(self._recent_frames)

    def _raise_failure(self):
        if self._failure is not None:
            raise RuntimeError(f'Torque camera failed: {self._failure}') from self._failure

    def _wait_for_frames(self, predicate, timeout):
        with self._changed:
            if not self._changed.wait_for(lambda: predicate() or self._failure is not None, timeout):
                raise RuntimeError('Torque camera did not deliver the required frames in time')
            self._raise_failure()

    def _fail(self, error):
        with self._changed:
            if self._failure is None:
                self._failure = error
            self._changed.notify_all()

    def _record(self):
        buffered = []
        finalize = None
        initialized = False
        report = {'started_utc': datetime.now(timezone.utc).isoformat(), 'saved_count': 0,
                  'requested_serial': self.SERIAL, 'transport': 'gige'}
        try:
            sdk = load_sdk(os.environ.get('MVS_IMPORT_DIR', str(DEFAULT_IMPORT)))
            initialize = getattr(sdk.MvCamera, 'MV_CC_Initialize', None)
            finalize = getattr(sdk.MvCamera, 'MV_CC_Finalize', None)
            if initialize:
                sdk_check(initialize(), 'Initialize')
                initialized = True
            devices, descriptions = enumerate_devices(sdk, 'gige')
            matches = [d for d in descriptions if d['serial'] == self.SERIAL]
            if len(matches) != 1:
                raise RuntimeError('Torque camera not found uniquely')
            report['camera'] = matches[0]
            with TriggerCamera(sdk, devices, matches[0]['index'], self.EXPOSURE_US, 6, self.WINDOW) as camera:
                next_trigger = time.monotonic()
                while not self._stop.is_set():
                    if self.FRAME_PERIOD_S and self._stop.wait(max(0, next_trigger - time.monotonic())):
                        break
                    if len(buffered) == self.MAX_FRAMES:
                        raise RuntimeError('Torque camera frame buffer filled')
                    next_trigger = time.monotonic() + self.FRAME_PERIOD_S
                    pixels, metadata = camera.capture(timeout_ms=250)
                    metadata.update(camera=matches[0], capture_index=len(buffered))
                    buffered.append((pixels, metadata))
                    with self._changed:
                        self._timestamps.append(metadata['trigger_monotonic_ns'])
                        self._recent_frames.append((pixels, metadata))
                        self._last_received = metadata['received_monotonic_ns']
                        self._changed.notify_all()
        except Exception as error:
            self._fail(error)
        finally:
            try:
                if finalize and initialized:
                    sdk_check(finalize(), 'Finalize')
            except Exception as error:
                self._fail(error)
            # Report capture failures immediately, but wait for the caller's stop
            # or context exit before doing disk work.
            self._stop.wait()
            for index, (pixels, metadata) in enumerate(buffered):
                try:
                    save_frame(pixels, metadata, self.session / f'frame_{index:05d}.png')
                    report['saved_count'] += 1
                except Exception as error:
                    self._fail(error)
                    break
            report.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                          captured_count=len(buffered), post_stop_monotonic_ns=self._post_stop,
                          status='failed' if self._failure else 'capture_completed')
            if self._failure:
                report['error'] = str(self._failure)
            try:
                with (self.session / 'session.json').open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2)
            except Exception as error:
                self._fail(error)

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        # Larger acquisition windows can contain more than the torque probe's
        # normal burst. Allow the stopped worker time to finish those sidecars.
        self._thread.join(timeout=max(20, 5 + .35 * len(self._timestamps)))
        if exc_type is None:
            if self._thread.is_alive():
                raise RuntimeError('Torque camera worker did not finish saving in time')
            self._raise_failure()
