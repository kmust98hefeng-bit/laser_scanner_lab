"""One explicit manual capture request at a time, with correlated save outcomes."""
from uuid import uuid4
from .laser_capture import declared_laser


class CaptureController:
    def __init__(self, window):
        self.window = window
        self.pending = None
        self.last_outcome = None
        window.camera.capture_progress.connect(self.progress)
        window.camera.capture_completed.connect(self.completed)

    def request(self):
        w = self.window
        if self.pending is not None or not w.capture_button.isEnabled(): return
        state = w.capture_laser.currentData()
        try:
            laser = declared_laser(state, w.capture_laser_id.text()) if state else None
        except ValueError as exc:
            w.capture_status.setText(str(exc))
            return
        request = uuid4().hex
        self.pending = request
        w.capture_status.setText('采集请求已排队，等待相机取得新图像。')
        w.capture_error.clear(); w.capture_error.hide()
        w.refresh_controls()
        options = dict(capture_request_id=request, add_to_calibration=w.add_to_calibration.isChecked())
        if laser is not None:
            options['laser_capture'] = laser
        w.camera.submit('capture', **options)

    def progress(self, state):
        if self.pending is None or state.get('request_id') != self.pending: return
        self.window.capture_status.setText('正在取得新图像，等待曝光和传输…' if state['phase'] == 'acquiring'
                                           else '已取得图像，正在保存原图、元数据和采集清单…')

    def completed(self, outcome):
        if self.pending is None or outcome.get('request_id') != self.pending: return
        w = self.window
        self.pending = None; self.last_outcome = dict(outcome)
        if outcome.get('success'):
            w.capture_status.setText('本次原图已保存，可在下方或采集记录中回看。')
            w.capture_status.setToolTip(outcome.get('image_path') or '')
            w.capture_error.clear(); w.capture_error.hide()
        else:
            if outcome.get('cancelled'):
                message = '本次请求尚未执行，已取消。'
            elif outcome.get('uncertain'):
                message = '本次保存状态未确认，文件已保留。请先检查采集记录和会话目录，避免重复采集。'
            elif outcome.get('phase') == 'saving':
                message = '图像已取得，但保存未完成。请检查原因和采集记录；再次采集会重新曝光。'
            else:
                message = '本次未取得可保存的新图像。排除故障后可重新采集。'
            w.capture_status.setText(message)
            details = ['请求编号：' + outcome['request_id'], '原因：' + (outcome.get('error') or '未提供详细原因')]
            if outcome.get('session_directory'): details.append('会话目录：' + outcome['session_directory'])
            w.capture_error.setPlainText('\n'.join(details)); w.capture_error.show()
            w.capture_status.setToolTip('')
        w.refresh_controls()
