"""Live P100S telemetry and parameter readback in the workbench."""
from collections import deque

from PyQt5.QtCore import QPointF, QRectF, Qt, QUrl
from PyQt5.QtGui import QColor, QDesktopServices, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                             QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                             QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from p100s_internal_speed import FACTORY_TRIAL_RPM, FACTORY_TRIAL_SECONDS
from p100s_jog import signed16
from .motion_outcome import MotionOutcomeWidget, stage_activity_text
from .themes import colors_for
from .widgets import Card


PARAMETER_NAMES = {
    1: '电机型号代码', 2: '固件版本', 4: '控制方式', 5: '速度比例增益', 6: '速度积分时间（ms）',
    7: '转矩滤波', 8: '速度检测滤波', 9: '位置比例增益', 11: '每转指令脉冲数',
    19: '位置指令滤波（0.1 ms）', 21: 'JOG 速度（rpm）', 22: '速度指令来源',
    23: '电机速度上限（rpm）', 24: '内部速度给定', 34: '内部 CCW 限矩（%）', 35: '内部 CW 限矩（%）',
    36: '外部 CCW 限矩（%）', 37: '外部 CW 限矩（%）', 42: '速度 S 曲线', 53: '软件使能',
    63: '负载惯量比参数', 71: '站号', 72: '通信速率参数', 73: '串口格式参数',
    74: '通信故障处理', 95: '编码器参数', 100: '位置滤波类型',
}
CONTROL_MODES = {1: '速度模式', 0: '位置模式'}


class VerifiedMotionControls(QWidget):
    def __init__(self, worker, stop, *, wide=False):
        super().__init__()
        self.worker = worker
        self.state = {}
        self.closing = False
        self.displayed_mode = None
        self.mode_selector = QComboBox()
        for value, name in CONTROL_MODES.items():
            self.mode_selector.addItem(name, value)
        self.mode_selector.setCurrentIndex(-1)
        self.mode_selector.setPlaceholderText('选择控制模式')
        self.mode_selector.setAccessibleName('目标控制模式')
        self.mode_apply_button = QPushButton('切换模式')
        self.mode_apply_button.setCursor(Qt.PointingHandCursor)
        self.mode_status = QLabel()
        self.mode_status.setWordWrap(True)
        self.position_status = QLabel()
        self.position_status.setWordWrap(True)
        self.position_status.setToolTip('驱动器电机侧位置监视值，单位为计数')
        self.position_check_button = QPushButton('检查位置配置')
        self.position_check_button.setToolTip('只读核对内部位置槽、脉冲单位、到位信号及出厂限值')
        self.position_check_button.clicked.connect(lambda: self.worker.submit('position_inspect'))
        self.position_report_button = QPushButton('查看位置配置记录')
        self.position_report_button.clicked.connect(self.open_position_report)
        self.position_check_summary = QLabel()
        self.position_check_summary.setTextFormat(Qt.PlainText)
        self.position_check_summary.setWordWrap(True)
        self.rpm = QSpinBox()
        self.rpm.setRange(FACTORY_TRIAL_RPM, FACTORY_TRIAL_RPM)
        self.rpm.setValue(FACTORY_TRIAL_RPM)
        self.rpm.setSuffix(' rpm')
        self.rpm.setButtonSymbols(QSpinBox.NoButtons)
        self.rpm.setReadOnly(True)
        self.rpm.setToolTip('正反向按钮使用相同的电机轴给定幅值')
        self.seconds = QDoubleSpinBox()
        self.seconds.setDecimals(1)
        self.seconds.setRange(.1, 5.0)
        self.seconds.setSingleStep(.1)
        self.seconds.setKeyboardTracking(False)
        self.seconds.setValue(FACTORY_TRIAL_SECONDS)
        self.seconds.setSuffix(' s')
        self.seconds.setAccessibleName('下次点动时长')
        self.seconds.setToolTip('可输入 0.1 至 5.0 秒，精确到 0.1 秒。修改在下次点动时生效。')
        self.direction = QComboBox()
        self.direction.addItem('正向', 1)
        self.direction.addItem('反向', -1)
        self.direction.setToolTip('零速检查采用所选方向的验收判据')

        self.forward_button = QPushButton('正向点动')
        self.reverse_button = QPushButton('反向点动')
        self.qualify_button = QPushButton('零速使能检查')
        self.stop_button = QPushButton('停止并撤能')
        self.stop_button.setObjectName('danger')
        self.forward_button.setToolTip(f'以 +{FACTORY_TRIAL_RPM} 电机 rpm 单次点动')
        self.reverse_button.setToolTip(f'以 −{FACTORY_TRIAL_RPM} 电机 rpm 单次点动')
        self.qualify_button.setToolTip('以零给定短暂使能，核对编码器和停稳')
        self.stop_button.setToolTip('通过串口请求停止与撤能。通信失联时使用物理急停。')
        self.forward_button.clicked.connect(lambda: self.request_motion(1))
        self.reverse_button.clicked.connect(lambda: self.request_motion(-1))
        self.qualify_button.clicked.connect(lambda: self.request_motion(self.direction.currentData(), check_only=True))
        self.stop_button.clicked.connect(stop)
        self.mode_selector.currentIndexChanged.connect(self.refresh_mode_button)
        self.mode_apply_button.clicked.connect(self.request_mode_switch)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.mode_selector, 1)
        mode_row.addWidget(self.mode_apply_button)
        layout.addLayout(mode_row)
        settings = QHBoxLayout() if wide else QVBoxLayout()
        form = QFormLayout()
        form.addRow('电机给定幅值', self.rpm)
        form.addRow('下次点动时长', self.seconds)
        form.addRow('零速检查方向', self.direction)
        actions = QGridLayout()
        for index, widget in enumerate((self.forward_button, self.reverse_button, self.qualify_button, self.stop_button)):
            widget.setCursor(Qt.PointingHandCursor)
            actions.addWidget(widget, index // 2, index % 2)
        settings.addLayout(actions, 1)
        settings.addLayout(form, 1)
        layout.addLayout(settings)
        layout.addWidget(self.mode_status)
        layout.addWidget(self.position_status)
        position_actions = QHBoxLayout()
        position_actions.addWidget(self.position_check_button)
        position_actions.addWidget(self.position_report_button)
        layout.addLayout(position_actions)
        layout.addWidget(self.position_check_summary)
        self.outcome = MotionOutcomeWidget()
        self.stop_outcome = MotionOutcomeWidget()
        layout.addWidget(self.outcome)
        layout.addWidget(self.stop_outcome)
        self.set_state({})

    def active_mode(self):
        state = self.state
        if not state.get('connected') or state.get('error'):
            return None
        if 'active_control_mode' in state:
            return state['active_control_mode']
        if state.get('source') == 'demo':
            return 1
        return state.get('mode', 1 if state.get('verified_trial_ready') is True else None)

    def control_idle(self):
        state = self.state
        return (not self.closing and state.get('connected') and not state.get('read_only')
                and not state.get('busy') and not state.get('error') and state.get('alarm') == 0
                and state.get('speed_rpm') == 0 and state.get('software_enable') == 0
                and not state.get('control_recovery_required'))

    def ready(self):
        state = self.state
        if state.get('source') == 'demo':
            parameters = state.get('parameters') or {}
            profile_ready = bool(parameters) and all(
                self.worker.demo_parameters.get(address) == value for address, value in parameters.items())
        else:
            profile_ready = state.get('verified_trial_ready') is True
        return self.control_idle() and self.active_mode() == 1 and profile_ready

    def mode_switch_available(self):
        return (self.control_idle() and self.state.get('mode_switch_ready') is True
                and self.active_mode() in CONTROL_MODES)

    def refresh_mode_button(self):
        target = self.mode_selector.currentData()
        self.mode_apply_button.setEnabled(bool(self.mode_switch_available()
                                               and target in CONTROL_MODES and target != self.active_mode()))

    def position_readback(self):
        if not self.state.get('connected') or self.state.get('error'):
            return '电机侧计数 · 指令 — · 反馈 — · 跟随误差 —'
        raw = self.state.get('raw') or ()

        def count(words):
            if len(words) != 2:
                return '—'
            low, high = words
            return (signed16(high) << 16) | low

        command = count(raw[3:5])
        feedback = count(raw[1:3] if len(raw) >= 3 else self.state.get('position_words') or ())
        error = count(raw[5:7])
        return f'电机侧计数 · 指令 {command} · 反馈 {feedback} · 跟随误差 {error}'

    def set_state(self, state, *, closing=None):
        self.state = state
        if closing is not None:
            self.closing = closing
        mode = self.active_mode()
        if mode != self.displayed_mode:
            self.displayed_mode = mode
            self.mode_selector.setCurrentIndex(self.mode_selector.findData(mode))
        mode_name = CONTROL_MODES.get(mode)
        mode_note = f'当前为{mode_name}' if mode_name else '控制模式待读取'
        reason = state.get('mode_switch_reason')
        if state.get('connected') and reason and not state.get('busy') and not self.mode_switch_available():
            mode_note += f' · {reason}'
        self.mode_status.setText(mode_note)
        self.position_status.setText(self.position_readback())
        self.position_check_button.setEnabled(bool(state.get('connected') and not state.get('busy') and not self.closing))
        inspection = state.get('position_inspection') or {}
        self.position_report_button.setEnabled(bool(inspection.get('report_path')))
        if inspection.get('error'):
            self.position_check_summary.setText('位置配置读取失败：' + inspection['error'])
        elif inspection.get('issues'):
            self.position_check_summary.setText('上次位置检查：' + '；'.join(inspection['issues']))
        elif inspection:
            mode = '位置' if inspection.get('active_mode') == 0 else '速度'
            prefix = '演示 · ' if inspection.get('source') == 'demo' else ''
            self.position_check_summary.setText(prefix + f'上次检查为{mode}模式 · 每电机转 {inspection["pulses_per_motor_turn"]} 指令脉冲'
                                                '。配置基线一致，位置运动尚待验收；台面角度未标定。')
        else:
            self.position_check_summary.setText('检查位置配置可查看定位所需参数和不匹配项。')
        trigger_note = (inspection.get('trigger_diagnostics') or {}).get('message')
        if trigger_note and not inspection.get('error'):
            self.position_check_summary.setText(self.position_check_summary.text() + '\n' + trigger_note)
        self.position_check_summary.setToolTip('读取时间：' + inspection.get('sampled_utc', '尚未读取'))
        self.mode_selector.setEnabled(bool(self.mode_switch_available()))
        self.refresh_mode_button()
        ready = bool(self.ready())
        for item in (self.forward_button, self.reverse_button, self.qualify_button, self.direction):
            item.setEnabled(ready)
        self.seconds.setEnabled(not self.closing)
        self.stop_button.setEnabled(bool(state.get('connected') and not state.get('read_only')))
        self.outcome.set_outcome(state.get('motion_outcome'))
        self.stop_outcome.set_outcome(state.get('stop_outcome'))

    def open_position_report(self):
        path = (self.state.get('position_inspection') or {}).get('report_path')
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def request_motion(self, direction, *, check_only=False):
        if not self.ready():
            return
        self.seconds.interpretText()
        seconds = float(self.seconds.value())
        port = self.state.get('port')
        if self.state.get('source') != 'demo' and not self.confirm_site(direction, seconds, check_only):
            return
        if self.ready() and self.state.get('port') == port:
            action = 'verified_zero' if check_only else 'verified_jog'
            self.worker.submit(action, direction=direction, seconds=seconds, site_confirmed=True)

    def request_mode_switch(self):
        target = self.mode_selector.currentData()
        active = self.active_mode()
        if not self.mode_switch_available() or target not in CONTROL_MODES or target == active:
            return
        port, source = self.state.get('port'), self.state.get('source')
        if source != 'demo' and not self.confirm_mode_switch(target):
            return
        if (self.mode_switch_available() and self.active_mode() == active
                and self.mode_selector.currentData() == target
                and (self.state.get('port'), self.state.get('source')) == (port, source)):
            self.worker.submit('switch_control_mode', target_mode=target, site_confirmed=True)

    def confirm_mode_switch(self, target):
        name = CONTROL_MODES[target]
        dialog = QMessageBox(QMessageBox.Warning, f'确认切换到{name}',
                             '切换期间保持撤能，驱动器可能重启。', parent=self)
        dialog.setInformativeText('请确认转台已停稳，旋转范围内无人和障碍物，现场人员可操作物理急停。')
        cancel = dialog.addButton('取消', QMessageBox.RejectRole)
        execute = dialog.addButton('确认切换', QMessageBox.AcceptRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec_()
        return dialog.clickedButton() is execute

    def confirm_site(self, direction, seconds, check_only):
        label = '正向' if direction == 1 else '反向'
        if check_only:
            title = f'确认{label}零速检查'
            description = '电机给定 0 rpm，检查完成后撤能。'
        else:
            title = f'确认{label}点动'
            description = f'电机给定 {direction * FACTORY_TRIAL_RPM:+d} rpm，计划运行 {seconds:.1f} 秒。'
        dialog = QMessageBox(QMessageBox.Warning, title, description, parent=self)
        dialog.setInformativeText('请确认本次行程内无人和障碍物、夹具已固定，'
                                  '现场人员可操作物理急停，且独立失联停机可用。')
        cancel = dialog.addButton('取消', QMessageBox.RejectRole)
        execute = dialog.addButton('确认并执行', QMessageBox.AcceptRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec_()
        return dialog.clickedButton() is execute


class ServoCurves(QWidget):
    SERIES = (
        ('位置 · 相对首帧（计数）', ('command', 'position'), ('#336bca', '#16836d')),
        ('跟随误差（计数）', ('following_error',), ('#8a58b3',)),
        ('电机速度（rpm）', ('speed',), ('#267ca1',)),
        ('转矩（额定 %）', ('torque',), ('#ad6225',)),
    )

    def __init__(self):
        super().__init__()
        self.setMinimumSize(390, 420)
        self.samples = deque(maxlen=600)
        self.position_origin = None

    def clear(self):
        self.samples.clear()
        self.position_origin = None
        self.update()

    def add_sample(self, sample):
        if sample.get('new_trial'):
            self.clear()
        if self.position_origin is None and not sample.get('gap'):
            self.position_origin = sample['position']
        self.samples.append(sample)
        self.update()

    def value(self, row, key):
        if key in ('command', 'position'):
            # Preserve continuity if the signed 32-bit position wraps.
            return (row[key] - self.position_origin + 2**31) % 2**32 - 2**31
        return row[key]

    def paintEvent(self, event):
        colors = colors_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor(colors['secondary']))
        if not self.samples:
            painter.drawText(self.rect(), Qt.AlignCenter, '连接转台后显示实时数据')
            return
        end = self.samples[-1]['time']
        start = max(self.samples[0]['time'], end - 30)
        duration = max(1.0, end - start)
        visible = [row for row in self.samples if row['time'] >= start]
        height = (self.height() - 22) / len(self.SERIES)
        for index, (title, keys, ink) in enumerate(self.SERIES):
            top = index * height
            box = QRectF(72, top + 24, self.width() - 84, height - 32)
            painter.setPen(QColor(colors['secondary']))
            painter.drawText(QRectF(8, top, self.width() - 16, 22), Qt.AlignVCenter, title)
            latest = next((row for row in reversed(visible) if not row.get('gap')), None)
            if latest:
                values = [str(self.value(latest, key)) for key in keys]
                label = '指令 ' + values[0] + '   反馈 ' + values[1] if len(keys) == 2 else values[0]
                if visible[-1].get('gap'):
                    label += ' · 最后有效值'
                painter.drawText(QRectF(8, top, self.width() - 16, 22), Qt.AlignRight | Qt.AlignVCenter, label)
            values = [self.value(row, key) for row in visible if not row.get('gap') for key in keys]
            low, high = min(values, default=0), max(values, default=0)
            margin = max(1, (high - low) * 0.12)
            low, high = low - margin, high + margin
            for tick in (0, 0.5, 1):
                y = box.bottom() - box.height() * tick
                painter.setPen(QColor(colors['line']))
                painter.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
                painter.setPen(QColor(colors['secondary']))
                painter.drawText(QRectF(0, y - 8, box.left() - 7, 16), Qt.AlignRight | Qt.AlignVCenter,
                                 f'{low + tick * (high - low):.5g}')
            painter.save()
            painter.setClipRect(box.adjusted(-2, -2, 2, 2))
            for key, color in zip(keys, ink):
                painter.setPen(QPen(QColor(color), 2))
                points = QPolygonF()
                previous = None
                for row in visible:
                    if row.get('gap') or (previous is not None and row['time'] - previous > 0.75):
                        self.draw_points(painter, points)
                        points = QPolygonF()
                    previous = row['time']
                    if not row.get('gap'):
                        points.append(QPointF(box.left() + (row['time'] - start) / duration * box.width(),
                                              box.bottom() - (self.value(row, key) - low) / (high - low) * box.height()))
                self.draw_points(painter, points)
            painter.restore()
        painter.setPen(QColor(colors['secondary']))
        painter.drawText(QRectF(72, self.height() - 22, self.width() - 84, 20), Qt.AlignCenter,
                         f'时间（s） · 最近 {end - start:.1f} 秒')

    @staticmethod
    def draw_points(painter, points):
        if len(points) > 1:
            painter.drawPolyline(points)
        elif points:
            painter.drawPoint(points[0])


class ServoMonitorPage(QWidget):
    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        self.connected = self.monitoring = self.busy = False
        self.active_port = None
        self.port = QComboBox()
        self.connect_button = QPushButton('只读连接')
        self.connect_button.clicked.connect(self.toggle_connection)
        self.monitor_button = QPushButton('开始监视')
        self.monitor_button.clicked.connect(lambda: worker.submit('monitor', enabled=not self.monitoring))
        self.status_button = QPushButton('读取状态')
        self.status_button.clicked.connect(lambda: worker.submit('inspect'))
        self.parameter_button = QPushButton('读取 PA 参数')
        self.parameter_button.clicked.connect(self.refresh_parameters)
        self.control_button = QPushButton('控制连接')
        self.control_button.clicked.connect(self.connect_control)
        self.motion_controls = VerifiedMotionControls(worker, worker.request_stop, wide=True)
        self.forward_button = self.motion_controls.forward_button
        self.reverse_button = self.motion_controls.reverse_button
        self.qualify_button = self.motion_controls.qualify_button
        self.stop_button = self.motion_controls.stop_button
        self.mode_selector = self.motion_controls.mode_selector
        self.mode_apply_button = self.motion_controls.mode_apply_button
        self.motion_status = QLabel()
        self.motion_status.setWordWrap(True)
        self.short_pr_button = QPushButton('反向 192 脉冲')
        self.short_pr_button.clicked.connect(lambda: worker.submit('short_pr'))
        self.short_pr_status = QLabel()
        self.short_pr_status.setWordWrap(True)
        self.status = QLabel('未连接')
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        controls.addWidget(self.port, 1)
        refresh = QPushButton('刷新串口')
        refresh.clicked.connect(lambda: worker.submit('enumerate'))
        for widget in (refresh, self.connect_button, self.control_button, self.monitor_button, self.status_button):
            controls.addWidget(widget)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        motion = Card('转台控制')
        motion.box.addWidget(self.motion_controls)
        motion.box.addWidget(self.motion_status)
        if worker.demo:
            demo = QHBoxLayout()
            demo.addWidget(self.short_pr_button)
            demo.addWidget(self.short_pr_status, 1)
            motion.box.addLayout(demo)
        layout.addWidget(motion)
        content = QHBoxLayout()
        chart = Card('实时曲线', '蓝色为位置指令，绿色为位置反馈。位置和速度来自电机侧。')
        self.curves = ServoCurves()
        self.clear_curves_button = QPushButton('清空显示曲线')
        self.clear_curves_button.setToolTip('重置图表与位置显示起点')
        self.clear_curves_button.clicked.connect(self.curves.clear)
        chart.box.addWidget(self.clear_curves_button, alignment=Qt.AlignRight)
        chart.box.addWidget(self.curves, 1)
        content.addWidget(chart, 2)
        parameters = Card('PA 参数', '点击读取获取当前快照。未标注的参数以原始寄存器值显示。')
        self.parameter_status = QLabel('尚未读取')
        self.parameter_status.setWordWrap(True)
        parameters.box.addWidget(self.parameter_button, alignment=Qt.AlignLeft)
        parameters.box.addWidget(self.parameter_status)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['参数', '含义', '读回值'])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for index in (0, 2):
            self.table.horizontalHeader().setSectionResizeMode(index, QHeaderView.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        parameters.box.addWidget(self.table, 1)
        content.addWidget(parameters, 1)
        layout.addLayout(content, 1)
        worker.ports.connect(self.set_ports)
        worker.state.connect(self.set_state)
        worker.telemetry.connect(self.curves.add_sample)
        worker.parameter_snapshot.connect(self.set_parameters)
        self.latest_state = {}
        self.set_state({})

    def set_ports(self, items):
        selected = self.port.currentData() or 'COM3'
        self.port.clear()
        for item in items:
            self.port.addItem(f"{item['port']} · {item['description']}", item['port'])
        index = self.port.findData(selected)
        if index >= 0:
            self.port.setCurrentIndex(index)
        self.set_state(self.latest_state)

    def set_state(self, state):
        self.latest_state = state
        connected = state.get('connected', False)
        monitoring = state.get('monitoring', False)
        read_only = state.get('read_only', False)
        self.busy = state.get('busy', False)
        if not connected and self.connected:
            self.curves.clear()
            self.table.setRowCount(0)
            self.parameter_status.setText('尚未读取')
        self.connected, self.monitoring = connected, monitoring
        self.active_port = state.get('port') if connected else None
        self.port.setEnabled(not connected and not self.busy)
        self.connect_button.setText('断开' if connected else '只读连接')
        self.connect_button.setEnabled(not self.busy and (connected or self.port.count() > 0))
        self.monitor_button.setText('暂停监视' if monitoring else '开始监视')
        self.monitor_button.setEnabled(connected and not self.busy)
        self.status_button.setEnabled(connected and not self.busy)
        self.parameter_button.setEnabled(connected and not self.busy)
        self.clear_curves_button.setEnabled(connected)
        self.control_button.setText('切换控制连接' if connected and read_only else '控制连接')
        self.control_button.setEnabled(not self.busy and ((connected and read_only) or
                                       (not connected and self.port.count() > 0)))
        control = connected and not read_only
        self.motion_controls.set_state(state)
        recovery = state.get('control_recovery_required')
        if self.busy:
            motion_note = stage_activity_text(state)
        elif recovery == 'stop_unverified_use_physical_emergency_stop':
            motion_note = '停止状态未确认，请使用物理急停'
        elif recovery == 'restore_failed_motor_disable_verified':
            motion_note = '已撤能，面板配置恢复待确认。核对面板后点击读取状态。'
        elif recovery == 'control_mode_configuration_unverified':
            motion_note = '模式切换结果未确认。核对面板后点击读取状态。'
        elif not control:
            motion_note = '切换模式、点动和零速检查需要控制连接'
        elif state.get('error'):
            motion_note = '通信状态异常'
        elif state.get('alarm'):
            motion_note = '驱动器报警，请查看状态'
        elif self.motion_controls.active_mode() == 0:
            motion_note = '位置给定待实机验收，切回速度模式可点动'
        elif self.motion_controls.ready():
            motion_note = '已撤能，可执行单次点动'
        else:
            motion_note = state.get('verified_trial_reason') or '等待停稳和使能状态'
        self.motion_status.setText(motion_note)
        profile_ready = state.get('source') == 'demo'
        reason = state.get('short_pr_lock_reason')
        self.short_pr_button.setEnabled(control and not self.busy and not reason and profile_ready
                                        and self.motion_controls.active_mode() == 1
                                        and state.get('alarm') == 0 and state.get('speed_rpm') == 0
                                        and state.get('software_enable') == 0 and not state.get('error')
                                        and state.get('short_pr_result') not in ('pr_restore_unverified',
                                                                                'stop_unverified_use_physical_emergency_stop'))
        if self.busy:
            motion_note = state.get('short_pr_status') or '转台操作中'
        elif not control:
            motion_note = '短步需要控制连接'
        else:
            motion_note = reason or state.get('short_pr_status') or '演示短步'
            if not reason and not profile_ready:
                motion_note = '当前驱动配置不满足短步启动条件'
        self.short_pr_status.setText(motion_note)
        if state.get('error'):
            from .device_health import stage_connection_text
            self.status.setText(stage_connection_text(state))
        elif connected:
            mode = '只读连接' if state.get('read_only') else '共享转台连接'
            source = '演示' if state.get('source') == 'demo' else 'Modbus RTU · 9600 · 8N2 · 站号 1'
            status = '采样中' if monitoring else '监视已暂停'
            speed = state.get('speed_rpm')
            enable = {0: '已撤能', 1: '已使能'}.get(state.get('software_enable'), '使能状态待刷新')
            alarm = state.get('alarm')
            alarm_text = '无报警' if alarm == 0 else '报警未知' if alarm is None else f'报警 {alarm}'
            self.status.setText(f"{state.get('port') or ''} · {source} · {mode} · {status}\n"
                                f"电机 {speed if speed is not None else '—'} rpm · {enable} · {alarm_text}")
        else:
            self.status.setText('未连接')

    def toggle_connection(self):
        if self.connected:
            self.worker.submit('disconnect')
        elif self.port.currentData():
            self.worker.submit('connect', port=self.port.currentData(), read_only=True)

    def connect_control(self):
        port = self.active_port or self.port.currentData()
        if port:
            self.worker.submit('connect', port=port, monitoring=True)

    def refresh_parameters(self):
        self.parameter_status.setText('正在读取…')
        self.worker.submit('monitor_parameters')

    def set_parameters(self, result):
        if 'error' in result:
            self.parameter_status.setText('读取失败，旧快照保留：' + result['error'])
            return
        values = sorted((a, value) for a, value in result['values'].items() if a != 0)
        self.table.setRowCount(len(values))
        for row, (address, value) in enumerate(values):
            if address in (24, 35, 37) and value >= 32768:
                value -= 65536
            display = f'{value / 1000:.3f}' if address == 2 else str(value)
            for column, text in enumerate((f'PA-{address}', PARAMETER_NAMES.get(address, '原始值'), display)):
                self.table.setItem(row, column, QTableWidgetItem(text))
        stamp = result['sampled_utc'].replace('T', ' ').replace('+00:00', '').split('.')[0]
        self.parameter_status.setText('快照时间  ' + stamp + ' UTC')
