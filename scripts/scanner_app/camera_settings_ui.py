"""Keep editable camera requests separate from asynchronous readback."""
from pathlib import Path
from uuid import uuid4
from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QFileDialog
from .camera_settings import load_preset, make_preset, save_preset
from .core import ROOT
from .camera_ranges import range_error, range_summary


class CameraSettingsController:
    def __init__(self, window):
        self.window = window
        self.generation = 0
        self.dirty = False
        self.pending = None
        self.profile_serial = None
        self.notice = ''
        window.exposure.valueChanged.connect(self.edited)
        window.gain.valueChanged.connect(self.edited)
        window.exposure.lineEdit().textEdited.connect(self.edited)
        window.gain.lineEdit().textEdited.connect(self.edited)
        window.camera_combo.currentIndexChanged.connect(lambda: self.refresh())
        window.camera.settings_completed.connect(self.completed)
        self.refresh()

    def edited(self, *unused):
        self.generation += 1
        self.dirty = True
        self.notice = ''
        self.refresh()

    def values(self):
        return self.window.exposure.value(), self.window.gain.value()

    def set_values(self, exposure, gain):
        first, second = QSignalBlocker(self.window.exposure), QSignalBlocker(self.window.gain)
        self.window.exposure.setValue(exposure); self.window.gain.setValue(gain)
        del first, second

    def serial(self):
        state = self.window.camera_state
        return state.get('serial', '') if state.get('connected') else self.window.camera_combo.currentData() or ''

    def matches(self):
        return not self.profile_serial or self.profile_serial == self.serial()

    def refresh(self):
        window, state = self.window, self.window.camera_state
        lines = []
        if state.get('connected') and 'exposure_us' in state and 'gain_db' in state:
            lines.append(('上次回读' if state.get('error') else '已回读')
                         + f'：{state["exposure_us"]:.12g} μs · {state["gain_db"]:.12g} dB')
        else:
            lines.append('相机未连接 · 输入用于下次连接')
        if self.pending:
            lines.append('正在读取当前参数；输入保持不变。' if self.pending.get('action') == 'read_parameters'
                         else '正在应用；继续编辑将用于下一次应用。')
        elif self.dirty:
            lines.append('输入尚未应用到相机。')
        if self.profile_serial:
            lines.append('方案目标：' + self.profile_serial)
            if not self.matches(): lines.append('与当前相机不符；请载入匹配方案或恢复默认输入。')
        if self.notice: lines.append(self.notice)
        invalid = self.input_error()
        if invalid: lines.append(invalid + '；请调整输入。')
        window.camera_settings_label.setText('\n'.join(lines))
        ranges = state.get('parameter_ranges', {}) if state.get('connected') else {}
        bounds_text = (('演示参数范围\n' if window.demo else '最近读取的设备范围\n') + range_summary(ranges)
                       if state.get('connected') else '连接后读取设备范围；离线输入使用软件允许范围。')
        if state.get('parameters_read_utc'): bounds_text += '\n读取 UTC：' + state['parameters_read_utc'][:19].replace('T', ' ')
        window.camera_ranges_label.setText(bounds_text)
        window.camera_ranges_label.setToolTip('设备范围可能随工作模式变化；写入前会再次读取。\n'
            + (state.get('parameters_read_utc') or '尚无读取时间'))
        scanning = hasattr(window, 'scan_page') and window.scan_page.worker is not None
        editable = not window.closing and not scanning and self.pending is None and not window.camera_capture_check_running()
        window.camera_search_button.setEnabled(editable and not window.camera_search_pending and not state.get('connected'))
        window.camera_combo.setEnabled(editable and not window.camera_search_pending and not state.get('connected'))
        window.camera_preset_load_button.setEnabled(editable and not window.camera_search_pending)
        window.camera_preset_save_button.setEnabled(editable and not window.camera_search_pending and bool(self.serial()) and self.matches())
        window.camera_defaults_button.setEnabled(editable)
        window.camera_parameters_button.setEnabled(editable and bool(state.get('connected')) and self.matches() and not invalid)
        window.camera_read_parameters_button.setEnabled(editable and bool(state.get('connected')))
        window.camera_use_readback_button.setEnabled(editable and bool(state.get('connected')) and not state.get('error')
            and 'exposure_us' in state and 'gain_db' in state)
        window.camera_connect_button.setEnabled(editable and not window.camera_search_pending and
            (bool(state.get('connected')) or (bool(window.camera_combo.currentData()) and self.matches())))

    def on_state(self, state):
        if state.get('connected') and not state.get('error') and not self.dirty and self.pending is None:
            if 'exposure_us' in state and 'gain_db' in state:
                self.set_values(state['exposure_us'], state['gain_db'])
        self.refresh()

    def request(self, action, **extra):
        if (self.pending or (action != 'read_parameters' and not self.matches()) or self.window.closing
                or self.window.scan_page.worker is not None or self.window.camera_capture_check_running()):
            return False
        if action == 'connect' and self.window.camera_search_pending: return False
        if action == 'read_parameters' and not self.window.camera_state.get('connected'): return False
        if action == 'parameters' and self.input_error():
            self.notice = '输入超出设备范围，未提交写入。'; self.refresh(); return False
        exposure, gain = self.values()
        token = uuid4().hex
        self.pending = dict(request_id=token, generation=self.generation, action=action)
        self.notice = ''
        self.refresh()
        self.window.camera.submit(action, exposure=exposure, gain=gain, _settings_request=token, **extra)
        return True

    def completed(self, result):
        if not self.pending or result.get('request_id') != self.pending['request_id']:
            return
        sent = self.pending; self.pending = None
        if sent.get('action') == 'read_parameters':
            if result['success'] and result['connected']:
                self.dirty = self.dirty or self.values() != (result['exposure_us'], result['gain_db'])
            self.notice = ('已读取当前参数与范围；输入保持不变。' if result['success'] and result['connected']
                           else '读取未完成，输入保持不变：' + (result.get('error') or '相机未连接'))
            self.refresh(); return
        if result['success'] and result['connected']:
            if self.generation == sent['generation']:
                self.set_values(result['exposure_us'], result['gain_db'])
                self.dirty = False
                self.notice = '已应用并回读。'
            else:
                self.notice = '上次设置已应用；当前新输入仍未应用。'
        else:
            self.dirty = True
            self.notice = '应用未完成，保留输入：' + (result.get('error') or '相机未连接')
        self.refresh()

    def input_error(self):
        state = self.window.camera_state
        return range_error(state.get('parameter_ranges', {}), *self.values()) if state.get('connected') else ''

    def use_readback(self):
        if not self.window.camera_use_readback_button.isEnabled(): return
        state = self.window.camera_state
        self.profile_serial = None
        self.set_values(state['exposure_us'], state['gain_db'])
        self.generation += 1
        self.dirty = self.values() != (state['exposure_us'], state['gain_db'])
        self.notice = '已使用最近读回值，未写入设备。' + (' 输入按三位小数舍入。' if self.dirty else '')
        self.refresh()

    def defaults(self):
        self.profile_serial = None
        self.set_values(2000., 0.)
        self.edited()
        self.notice = '已恢复软件默认输入，尚未写入设备。'
        self.refresh()

    def choose_save(self):
        if not self.window.camera_preset_save_button.isEnabled(): return
        filename, _ = QFileDialog.getSaveFileName(self.window, '保存相机参数方案（输入值）',
            str(ROOT / 'configs' / 'camera_settings.json'), '相机参数方案 (*.json)')
        if filename:
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix('.json')
                if path.exists():
                    self.notice = '追加 .json 后文件已存在，请重新选择完整文件名。'
                    self.refresh(); return
            self.save(path)

    def save(self, path):
        if not self.window.camera_preset_save_button.isEnabled(): return False
        try:
            value = make_preset('demo' if self.window.demo else 'hardware', self.serial(), *self.values())
            save_preset(path, value)
        except (OSError, ValueError) as exc:
            self.notice = '保存失败：' + str(exc); self.refresh(); return False
        self.notice = '已保存输入值方案；不代表设备已应用。'
        self.refresh(); return True

    def choose_load(self):
        if not self.window.camera_preset_load_button.isEnabled(): return
        filename, _ = QFileDialog.getOpenFileName(self.window, '载入相机参数方案',
            str(ROOT / 'configs'), '相机参数方案 (*.json)')
        if filename: self.load(filename)

    def load(self, path):
        if not self.window.camera_preset_load_button.isEnabled(): return False
        try:
            value = load_preset(path)
            if value['source'] != ('demo' if self.window.demo else 'hardware'):
                raise ValueError('演示与硬件参数方案不能混用')
            if self.window.camera_state.get('connected') and value['serial'] != self.serial():
                raise ValueError('方案序列号与已连接相机不符')
        except (OSError, ValueError) as exc:
            self.notice = '载入失败：' + str(exc); self.refresh(); return False
        self.profile_serial = value['serial']
        combo = self.window.camera_combo
        index = combo.findData(value['serial'])
        if index < 0:
            combo.addItem('方案目标 · ' + value['serial'] + '（未搜索）', value['serial'])
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        self.set_values(value['exposure_us'], value['gain_db'])
        self.edited()
        self.notice = '已载入输入值；连接或点击应用后才写入设备。'
        if self.values() != (value['exposure_us'], value['gain_db']):
            self.notice += ' 输入框已按三位小数舍入，请核对后应用。'
        self.refresh(); return True
