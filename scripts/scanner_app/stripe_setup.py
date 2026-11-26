"""Preview reconstruction stripe settings and publish a new geometry revision."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QSpinBox, QVBoxLayout)

from .core import run_id
from .reconstruction import (_frame_stripe_profile, _json_file, _read_frame, _stripe_profile,
                             extract_stripe, prepare_reconstruction)
from .rotary_preview import verify_manifest
from .stripe_view import StripeView
from .task_control import TaskCancelled, checkpoint


def preview_stripe(paths, frame_index, override=None, *, frame_id=None, expected_inputs=None, cancel_event=None):
    checkpoint(cancel_event)
    prepared = prepare_reconstruction(**paths, cancel_event=cancel_event)
    if expected_inputs is not None and prepared['inputs'] != expected_inputs:
        raise ValueError('输入文件与检查记录不一致，请重新检查整批条纹。')
    records = list(prepared['records'].values())
    if frame_id is not None:
        frame_index = next((index for index, record in enumerate(records) if record['frame_id'] == frame_id), -1)
        if frame_index < 0:
            raise ValueError('检查记录中的帧已不在采集清单中，请重新检查整批条纹。')
    if not 0 <= frame_index < len(records):
        raise ValueError('帧编号超出采集清单范围')
    record = records[frame_index]
    channel, profile = _frame_stripe_profile(prepared, record['frame_id'])
    if override is not None:
        profile = _stripe_profile({'stripe': override}, prepared['size'])
    checkpoint(cancel_event)
    gray = _read_frame(record, prepared['manifest_path'].parent, prepared['size'], prepared['serial'])
    checkpoint(cancel_event)
    _, counts, details = extract_stripe(gray, profile, return_details=True)
    checkpoint(cancel_event)
    return dict(gray=gray, counts=counts, details=details, profile=profile, inputs=prepared['inputs'],
                channel=channel, laser_id=channel or prepared['laser_id'], frame_id=record['frame_id'],
                frame=record, frame_index=frame_index, total=len(records))


def save_stripe_revision(preview, directory, *, cancel_event=None):
    for item in preview['inputs'].values():
        verify_manifest(item['path'], item['sha256'], cancel_event)
    frame = preview['frame']
    _read_frame(frame, Path(preview['inputs']['manifest']['path']).parent,
                [frame['width'], frame['height']], frame.get('serial'))
    checkpoint(cancel_event)
    original = preview['inputs']['geometry']
    geometry, digest = _json_file(Path(original['path']), '几何文件')
    if digest != original['sha256']:
        raise ValueError('几何文件已变化，请重新预览')
    if preview['channel'] is None:
        geometry['stripe'] = preview['profile']
    else:
        geometry.setdefault('stripe_by_laser', {})[preview['channel']] = preview['profile']
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_id()
    with TemporaryDirectory(prefix='.stripe_', dir=root) as temporary:
        staging = Path(temporary)
        (staging / 'geometry.json').write_text(json.dumps(geometry, ensure_ascii=False, indent=2, allow_nan=False),
                                              encoding='utf-8')
        checkpoint(cancel_event)
        staging.rename(destination)
    return destination / 'geometry.json'


class StripeSetupWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, paths, index, override, parent, *, frame_id=None, expected_inputs=None, save=None):
        super().__init__(parent)
        self.paths, self.index, self.override = paths, index, override
        self.frame_id, self.expected_inputs = frame_id, expected_inputs
        self.cancel_event = Event()
        self.save = save

    def run(self):
        try:
            if self.save is None:
                result = preview_stripe(self.paths, self.index, self.override, frame_id=self.frame_id,
                                        expected_inputs=self.expected_inputs, cancel_event=self.cancel_event)
            else:
                preview, output_root = self.save
                result = {'saved_path': save_stripe_revision(preview, output_root, cancel_event=self.cancel_event)}
        except TaskCancelled:
            return
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(result)


class StripeSetupDialog(QDialog):
    def __init__(self, paths, output_root, parent=None, *, frame_id=None, expected_inputs=None):
        super().__init__(parent)
        self.paths, self.output_root = paths, output_root
        self.initial_frame_id, self.expected_inputs = frame_id, expected_inputs
        self.worker = self.preview = self.result_path = self.pending_done = None
        self.loading_controls = False
        self.setWindowTitle('预览与调整重建条纹')
        self.resize(1040, 740)
        if parent:
            self.setPalette(parent.window().palette())
            self.setStyleSheet(parent.window().styleSheet())
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.frame = QSpinBox(); self.frame.setRange(1, 1); self.frame.setPrefix('第 '); self.frame.setSuffix(' 帧')
        self.frame.setKeyboardTracking(False)
        self.axis = QComboBox()
        self.axis.addItem('逐行', 'rows'); self.axis.addItem('逐列', 'columns')
        self.contrast = QDoubleSpinBox(); self.contrast.setRange(.001, 254.999); self.contrast.setDecimals(3)
        self.contrast.setSuffix(' DN'); self.contrast.setKeyboardTracking(False)
        self.roi = QLineEdit(); self.roi.setPlaceholderText('x, y, 宽, 高。留空使用整张图')
        self.roi.setAccessibleName('原图检测区域')
        for control in (self.frame, self.axis, QLabel('最低对比度'), self.contrast, QLabel('检测区域'), self.roi):
            top.addWidget(control)
        layout.addLayout(top)
        self.view = StripeView(); layout.addWidget(self.view, 1)
        legend = QLabel('绿：通过　红：过曝　紫：多峰　黄：边缘　灰：低对比度　蓝框：检测区域')
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.status = QLabel(''); self.status.setWordWrap(True); self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.refresh_button = QPushButton('预览条纹'); self.refresh_button.clicked.connect(lambda: self.start())
        self.save_button = QPushButton('另存并使用'); self.save_button.clicked.connect(self.save)
        close = QPushButton('关闭'); close.clicked.connect(self.reject)
        actions.addWidget(self.refresh_button); actions.addStretch(); actions.addWidget(self.save_button); actions.addWidget(close)
        layout.addLayout(actions)
        self.frame.valueChanged.connect(lambda: self.start(load_defaults=True))
        self.axis.currentIndexChanged.connect(self.edited)
        self.contrast.valueChanged.connect(self.edited)
        self.roi.textChanged.connect(self.edited)
        self.start(load_defaults=True)

    def edited(self):
        if not self.loading_controls:
            self.preview = None
            self.view.clear()
            self.save_button.setEnabled(False)
            self.status.setText('参数已修改。点击预览检查本帧。')

    def start(self, *, load_defaults=False):
        if self.worker is not None or self.pending_done is not None:
            return
        override = None
        if not load_defaults and self.initial_frame_id is None:
            override = dict(scan_axis=self.axis.currentData(), min_contrast=self.contrast.value())
            if self.roi.text().strip():
                try:
                    override['roi'] = [int(value) for value in self.roi.text().replace('，', ',').split(',')]
                except ValueError:
                    self.status.setText('检测区域请输入 x、y、宽、高四个整数。')
                    return
        self.preview = None
        self.view.clear()
        self.status.setText('正在核对原图并提取条纹…')
        for control in (self.frame, self.axis, self.contrast, self.roi, self.refresh_button, self.save_button):
            control.setEnabled(False)
        self.worker = worker = StripeSetupWorker(self.paths, self.frame.value() - 1, override, self,
                                                frame_id=self.initial_frame_id, expected_inputs=self.expected_inputs)
        worker.completed.connect(self.show_preview)
        worker.failed.connect(lambda error: self.status.setText(error))
        worker.finished.connect(self.finished)
        worker.start()

    def show_preview(self, result):
        if self.pending_done is not None:
            return
        self.initial_frame_id = None
        self.preview = result
        profile, counts = result['profile'], result['counts']
        self.loading_controls = True
        try:
            self.frame.setMaximum(result['total'])
            self.frame.setValue(result['frame_index'] + 1)
            self.axis.setCurrentIndex(self.axis.findData(profile['scan_axis']))
            self.contrast.setValue(profile['min_contrast'])
            self.roi.setText(', '.join(map(str, profile['roi'])))
        finally:
            self.loading_controls = False
        self.view.set_frame(result['gray'], profile, result['details'])
        self.status.setText(f"激光 {result['laser_id']} · 帧 {result['frame_id']}\n"
                            f"通过 {counts['stripe_points']}/{counts['profiles']} · 低对比度 {counts['low_contrast']} · "
                            f"过曝 {counts['saturated']} · 多峰 {counts['ambiguous']} · 边缘 {counts['at_roi_edge']}")

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        if self.pending_done is not None:
            super().done(self.pending_done)
            return
        if self.result_path is not None:
            super().done(QDialog.Accepted)
            return
        for control in (self.frame, self.axis, self.contrast, self.roi, self.refresh_button):
            control.setEnabled(True)
        self.save_button.setEnabled(self.preview is not None)

    def save(self):
        if self.preview is None or self.worker is not None:
            return
        self.status.setText('正在复核输入并保存几何文件…')
        for control in (self.frame, self.axis, self.contrast, self.roi, self.refresh_button, self.save_button):
            control.setEnabled(False)
        self.worker = worker = StripeSetupWorker(None, None, None, self, save=(self.preview, self.output_root))
        worker.completed.connect(self.saved)
        worker.failed.connect(lambda error: self.status.setText(error))
        worker.finished.connect(self.finished)
        worker.start()

    def saved(self, result):
        self.result_path = result['saved_path']

    def done(self, code):
        if self.worker is None:
            super().done(code)
        elif self.pending_done is None:
            self.pending_done = code
            self.worker.cancel_event.set()
            self.setEnabled(False)
