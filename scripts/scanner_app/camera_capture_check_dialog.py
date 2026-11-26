"""Set up and review camera-only acquisition verification."""
from threading import Event
from uuid import uuid4

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel, QProgressBar,
                             QPushButton, QSpinBox, QVBoxLayout)

from .camera_capture_check import MAX_FRAMES
from .camera_window import require_full_window


class CameraCaptureCheckDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pending = self.cancel_event = self.report = None
        self.setWindowTitle('相机连续采集验收')
        self.setModal(True)
        self.resize(530, 330)
        layout = QVBoxLayout(self)
        note = QLabel('以当前相机参数逐张软件触发，原图保存到单独会话，随后核对清单与文件。验收仅操作相机。')
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.count = QSpinBox()
        self.count.setRange(2, MAX_FRAMES)
        self.count.setValue(10)
        form.addRow('验收帧数', self.count)
        layout.addLayout(form)
        self.identity = QLabel()
        self.status = QLabel()
        for label in (self.identity, self.status):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(label)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        layout.addStretch()
        controls = QHBoxLayout()
        self.start_button = QPushButton('开始验收')
        self.start_button.setObjectName('primary')
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton('取消采集')
        self.cancel_button.clicked.connect(self.cancel)
        self.folder_button = QPushButton('打开原图与报告目录')
        self.folder_button.clicked.connect(self.open_folder)
        self.close_button = QPushButton('关闭')
        self.close_button.clicked.connect(self.reject)
        for button in (self.start_button, self.cancel_button, self.folder_button, self.close_button):
            controls.addWidget(button)
        layout.addLayout(controls)
        window.camera.capture_check_progress.connect(self.update_progress)
        window.camera.capture_check_completed.connect(self.completed)
        self.refresh()

    def inputs(self):
        w = self.window
        state, frame = w.camera_state, w.latest_camera_metadata
        if (w.closing or w.scan_page.worker is not None or w.capture_control.pending is not None
                or w.camera_settings.pending is not None or not state.get('connected') or not state.get('frame_available')
                or not state.get('serial') or frame.get('serial') != state['serial']
                or not frame.get('width') or not frame.get('height')):
            return None
        size = (frame['width'], frame['height'])
        try:
            require_full_window(frame, size)
        except ValueError:
            return None
        return dict(serial=state['serial'], size=size,
                    exposure_us=state['exposure_us'], gain_db=state['gain_db'])

    def refresh(self):
        values = self.inputs()
        if self.pending is None:
            self.identity.setText(
                f'{values["serial"]} · {values["size"][0]} × {values["size"][1]}\n'
                f'曝光 {values["exposure_us"]:g} μs · 增益 {values["gain_db"]:g} dB' if values else
                '连接相机并取得全幅预览帧后可验收。')
        self.start_button.setEnabled(values is not None and self.pending is None)
        self.count.setEnabled(self.pending is None)
        self.cancel_button.setEnabled(self.pending is not None and not self.cancel_event.is_set())
        self.close_button.setEnabled(self.pending is None)
        self.folder_button.setEnabled(bool(self.pending is None and self.report and self.report.get('session_directory')))

    def start(self):
        values = self.inputs()
        if self.pending is not None or values is None:
            return
        self.pending, self.cancel_event, self.report = uuid4().hex, Event(), None
        count = self.count.value()
        self.progress.setRange(0, count)
        self.progress.setValue(0)
        self.status.setText('正在核对相机读回和存储空间…')
        self.window.camera.submit('capture_check', request_id=self.pending, cancel_event=self.cancel_event,
                                  count=count, **values)
        self.window.refresh_controls()

    def update_progress(self, request, phase, done, total):
        if request != self.pending:
            return
        self.progress.setValue(done)
        if phase == 'verify':
            self.status.setText(f'已写入 {done}/{total} 张 · 正在核对已保存文件…')
        elif not self.cancel_event.is_set():
            self.status.setText(f'第 {done + 1}/{total} 张 · ' + ('正在触发' if phase == 'capture' else '正在保存'))

    def cancel(self):
        if self.pending is not None:
            self.cancel_event.set()
            self.status.setText('已请求停止，等待当前操作结束并核对已保存文件…')
            self.refresh()

    def completed(self, result):
        if result['request_id'] != self.pending:
            return
        self.pending, self.report = None, result
        status = {'passed': '验收通过', 'failed': '验收未通过', 'cancelled': '验收已取消'}[result['status']]
        count = len(result['frames'])
        self.progress.setValue(count)
        lines = [f'{status} · 已保存 {count}/{result["requested_frames"]} 张']
        if (result.get('file_verification') or {}).get('passed') and count:
            lines.append('原图、配对元数据和清单回读一致。')
        if 'trigger_to_receive_ms' in result:
            timing = result['trigger_to_receive_ms']
            lines.append(f'触发至接收 {timing["minimum"]:.1f}–{timing["maximum"]:.1f} ms')
        if result.get('error'):
            lines.append(result['error'])
        if result.get('save_uncertain'):
            lines.append('最后一次保存状态未确认，请查看会话中的原图和元数据。')
        if result.get('report_error'):
            lines.append('报告写入失败 · ' + result['report_error'])
        self.status.setText('\n'.join(lines))
        self.window.log('success' if result['status'] == 'passed' else 'warning', lines[0])
        if result.get('session_directory') and not self.window.closing:
            self.window.refresh_sessions()
        self.window.refresh_controls()

    def open_folder(self):
        if self.report and self.report.get('session_directory'):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.report['session_directory']))

    def reject(self):
        if self.pending is not None:
            self.cancel()
        else:
            super().reject()
