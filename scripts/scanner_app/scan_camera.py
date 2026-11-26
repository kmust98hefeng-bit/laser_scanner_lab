"""Bridge scanner jobs to the existing camera owner without SDK cross-thread calls."""
from concurrent.futures import TimeoutError
import time

from .task_control import checkpoint


class WorkerScanCamera:
    def __init__(self, worker, cancel_event):
        self.worker, self.cancel_event = worker, cancel_event
        self.job_id = None

    def wait(self, future, timeout=15., cancellable=True):
        deadline = time.monotonic() + timeout
        try:
            while True:
                if cancellable:
                    checkpoint(self.cancel_event)
                try:
                    return future.result(timeout=min(.05, max(.001, deadline - time.monotonic())))
                except TimeoutError:
                    if future.done():
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError('相机任务应答超时')
        except Exception:
            future.cancel()
            raise

    def prepare(self, plan, job_id):
        self.job_id = job_id
        self.wait(self.worker.scan_request('scan_reserve', plan=plan, job_id=job_id))

    def request_capture(self, request_id):
        return self.worker.scan_request('scan_capture', request_id=request_id, job_id=self.job_id)

    def release(self):
        if self.job_id is not None:
            # FIFO release follows any in-flight exposure, including cancellation.
            self.wait(self.worker.scan_request('scan_release', job_id=self.job_id), cancellable=False)
