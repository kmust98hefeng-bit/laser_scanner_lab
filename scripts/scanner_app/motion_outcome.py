"""Operator summary of a completed turntable operation."""
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget


def stage_activity_text(state):
    phase = state.get('phase')
    if phase == 'moving' and state.get('motion_elapsed') is not None and state.get('motion_seconds'):
        return f'正在点动 · {state["motion_elapsed"]:.1f} / {state["motion_seconds"]:g} s'
    return {'checking': '正在核对状态', 'qualifying': '零速使能检查', 'moving': '正在点动',
            'stop_requested': '已请求停止，等待驱动器响应', 'stopping': '正在核验撤能和停稳',
            'switching': '正在切换并核对驱动器模式',
            'restarting': '驱动器重启中，等待读回模式'}.get(phase, '转台操作中')


def summarize_motion(result, message):
    action = result['action']
    motion = result.get('motion_samples', ())
    zero = result.get('zero_reference_enable_samples', ())
    stop = result.get('stop') or result.get('cleanup_stop') or {}
    samples = [*result.get('baseline_samples', ()), *zero, *motion,
               *result.get('stop_samples', ()), *stop.get('samples', ()), *result.get('final_stopped', ())]
    speeds = [row['speed_rpm'] for row in motion or zero if row.get('speed_rpm') is not None]
    alarms = sorted({row['alarm'] for row in samples if row.get('alarm')})
    threshold = result.get('host_speed_stop_rpm')
    exceeded = bool(threshold and any(max(abs(row['speed_rpm']), abs(row.get('encoder_estimated_motor_rpm', 0))) > threshold
                                      for row in motion))
    return {'action': action, 'message': message, 'source': result['source'],
            'rpm': result.get('requested_motor_rpm'), 'seconds': result.get('requested_seconds'),
            'elapsed': result.get('motion_interval_until_stop_attempt_s'),
            'measured_range': [min(speeds), max(speeds)] if speeds else None,
            'alarms': alarms if samples else None,
            'overspeed': (1 in alarms or exceeded) if motion or alarms else None,
            'stopped': stop.get('confirmed') or None, 'path': result.get('report_path')}


class MotionOutcomeWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.current = None
        self.headline = QLabel()
        self.headline.setWordWrap(True)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.open_report = QPushButton('查看记录')
        self.open_report.setCursor(Qt.PointingHandCursor)
        self.open_report.clicked.connect(self.open)
        header = QHBoxLayout()
        header.addWidget(self.headline, 1)
        header.addWidget(self.open_report)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addLayout(header)
        layout.addWidget(self.details)
        self.hide()

    def set_outcome(self, outcome):
        if outcome == self.current:
            return
        self.current = outcome
        self.setVisible(bool(outcome))
        if not outcome:
            return
        action = {'verified_jog': '点动', 'verified_zero': '零速检查', 'stop': '停止'}[outcome['action']]
        prefix = '模拟' if outcome['source'] == 'demo' else '上次'
        self.headline.setText(f'{prefix}{action} · {outcome["message"]}')
        details = []
        if outcome['rpm'] and outcome['seconds'] is not None:
            details.append(f'设定 {outcome["rpm"]:+g} rpm / {outcome["seconds"]:g} s')
        if outcome['elapsed'] is not None:
            details.append(f'至停机请求 {outcome["elapsed"]:.2f} s')
        if outcome['measured_range'] is not None:
            low, high = outcome['measured_range']
            speed_label = '模拟速度' if outcome['source'] == 'demo' else '电机实测'
            value = f'{low} rpm' if low == high else f'{low} 至 {high} rpm'
            details.append(f'{speed_label} {value}')
        elif outcome['action'] != 'stop':
            details.append('无实测速度样本')
        alarms = outcome['alarms']
        if alarms is not None:
            details.append('报警 ' + '、'.join(f'Err {alarm}' for alarm in alarms) if alarms else '采样无报警')
        if outcome['overspeed'] is not None:
            details.append('检测到超速' if outcome['overspeed'] else '采样未检测到超速')
        if outcome['stopped']:
            details.append('撤能停稳已确认')
        self.details.setText(' · '.join(details))
        self.details.setVisible(bool(details))
        self.open_report.setVisible(bool(outcome['path']))

    def open(self):
        if self.current and self.current['path']:
            path = self.current['path']
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
                QMessageBox.warning(self, '无法打开记录', f'记录文件\n{path}')
