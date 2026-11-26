"""Cancellation checkpoints for processing recorded data."""


class TaskCancelled(Exception):
    pass


def checkpoint(cancel_event, on_progress=None, done=0, total=0, message=''):
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelled('任务已取消')
    if on_progress is not None:
        on_progress(done, total, message)
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelled('任务已取消')
