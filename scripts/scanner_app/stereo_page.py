"""Workbench page for stationary stereo capture, calibration and point clouds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QHBoxLayout, QInputDialog, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from .core import ROOT
from .stereo_data import calibrate, load_pair, reconstruct, station_names, trigger_gap


class StereoPage(QWidget):
    def __init__(self, worker, sdk_path):
        super().__init__()
        self.worker, self.sdk_path = worker, sdk_path
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stereo-analysis')
        self.job = self.preview = None
        self.connected = self.closing = False
        self.pair_path = self.model_path = self.output_path = None
        self.station = None
        self.stations = []
        layout = QVBoxLayout(self)
        device = QGroupBox('双目相机')
        row = QHBoxLayout(device)
        self.search = self.button(row, '搜索相机', lambda: self.request('search', sdk_path=self.sdk_path()))
        self.choices = []
        for name in ('A', 'B'):
            row.addWidget(QLabel(name))
            combo = QComboBox()
            combo.setMinimumContentsLength(11)
            row.addWidget(combo, 1)
            self.choices.append(combo)
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(1, 1_000_000)
        self.exposure.setValue(6000)
        self.exposure.setSuffix(' µs')
        row.addWidget(QLabel('曝光'))
        row.addWidget(self.exposure)
        self.connection = self.button(row, '连接双机', self.toggle_connection)
        layout.addWidget(device)
        views = QHBoxLayout()
        self.images, self.names = [], []
        for name in ('A', 'B'):
            column = QVBoxLayout()
            title = QLabel(f'相机 {name}')
            column.addWidget(title)
            label = QLabel('等待图像')
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet('background: #17202c; color: #d6e2ec; border-radius: 6px')
            label.setMinimumSize(180, 135)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
            column.addWidget(label, 1)
            views.addLayout(column, 1)
            self.images.append(label)
            self.names.append(title)
        layout.addLayout(views, 1)
        controls = QHBoxLayout()
        self.live = self.button(controls, '实时预览', self.refresh)
        self.live.setCheckable(True)
        self.corners = QCheckBox('显示棋盘角点')
        controls.addWidget(self.corners)
        self.role = QComboBox()
        for name, role in [('普通图对', 'pair'), ('棋盘 · 拟合站', 'fit'), ('棋盘 · 留出站', 'holdout')]:
            self.role.addItem(name, role)
        controls.addWidget(self.role)
        self.save = self.button(controls, '拍摄并保存', lambda: self.request('save', role=self.role.currentData()))
        self.open_pair = self.button(controls, '打开已有图对', self.select_pair)
        self.gap = QLabel()
        controls.addWidget(self.gap, 1)
        layout.addLayout(controls)
        layout.addWidget(QLabel('双机依次软件触发。拍摄时保持工件静止；标定时关闭激光，使用 11 × 8 内角点、10 mm 格距的棋盘。'))
        analysis = QGroupBox('标定与三角化')
        form = QFormLayout(analysis)
        stations = QHBoxLayout()
        self.station_count = QLabel('0 个站位')
        stations.addWidget(self.station_count)
        self.add = self.button(stations, '添加站位文件', self.add_stations)
        self.clear = self.button(stations, '清空列表', self.clear_stations)
        self.solve = self.button(stations, '求解双目标定', self.solve_stations)
        self.solve.setToolTip('至少 8 个拟合姿态和 3 个独立留出姿态，双机顺序须一致')
        stations.addStretch(1)
        form.addRow('标定数据', stations)
        models = QHBoxLayout()
        self.model_label = QLabel('尚未选择')
        models.addWidget(self.model_label, 1)
        self.pick_model = self.button(models, '选择 stereo.json', self.select_model)
        form.addRow('双目标定', models)
        self.pair_label = QLabel('尚未选择')
        form.addRow('已选图对', self.pair_label)
        generate = QHBoxLayout()
        self.method = QComboBox()
        self.method.addItem('棋盘角点', 'board')
        self.method.addItem('工件表面纹理（稀疏）', 'texture')
        generate.addWidget(self.method)
        self.build_cloud = self.button(generate, '生成 PLY 点云', self.make_cloud)
        self.open_result = self.button(generate, '打开结果目录', self.open_folder)
        generate.addStretch(1)
        form.addRow('当前图对', generate)
        layout.addWidget(analysis)
        self.status = QLabel('搜索并连接两台相机，或打开已有图对进行离线重建。')
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(120)
        worker.state.connect(self.device_state)
        self.refresh()

    @staticmethod
    def button(row, text, slot):
        b = QPushButton(text)
        b.clicked.connect(lambda: slot())
        row.addWidget(b)
        return b

    def refresh(self):
        idle = self.job is None and not self.closing
        self.search.setEnabled(idle and not self.connected)
        for combo in self.choices:
            combo.setEnabled(idle and not self.connected)
        self.exposure.setEnabled(idle and not self.connected)
        self.connection.setEnabled(idle and (self.connected or all(c.count() >= 2 for c in self.choices)))
        self.connection.setText('断开双机' if self.connected else '连接双机')
        self.live.setEnabled(idle and self.connected)
        self.save.setEnabled(idle and self.connected)
        for button in (self.open_pair, self.add, self.pick_model):
            button.setEnabled(idle)
        self.station_count.setText(f'{len(self.stations)} 个文件')
        self.station_count.setToolTip('\n'.join(map(str, self.stations)))
        self.clear.setEnabled(idle and bool(self.stations))
        self.solve.setEnabled(idle and bool(self.stations))
        self.build_cloud.setEnabled(idle and bool(self.model_path and self.pair_path))
        self.open_result.setEnabled(bool(self.output_path))

    def start(self, kind, future, message):
        self.job = (kind, future)
        self.status.setText(message)
        self.refresh()

    def device_state(self, state):
        if 'stereo_serials' in state:
            self.connected = bool(state['stereo_serials'])
            if not self.connected:
                self.live.setChecked(False)
            self.refresh()

    def request(self, action, **kwargs):
        self.start(action, self.worker.scan_request('stereo_' + action, **kwargs),
                   dict(search='正在搜索设备…', connect='正在连接双机…', close='正在释放相机…',
                        save='正在拍摄并保存原图…')[action])

    def toggle_connection(self):
        if self.connected:
            self.live.setChecked(False)
            self.request('close')
            return
        serials = [combo.currentData() for combo in self.choices]
        self.request('connect', serials=serials, exposure=self.exposure.value(), sdk_path=self.sdk_path())

    def select_pair(self):
        name, _ = QFileDialog.getOpenFileName(self, '选择完整图对或静止棋盘站位', str(ROOT / 'captures'),
                                              '成对采集 (pair.json pose.json report.json)')
        if name:
            self.live.setChecked(False)
            path = Path(name)
            if path.name == 'report.json':
                self.start('choose_station', self.executor.submit(lambda: (path, station_names(path))), '正在读取站位…')
            else:
                self.load_station(path, None)

    def load_station(self, path, station):
        self.start('load', self.executor.submit(lambda: (path, load_pair(path, station), station)), '正在校验两张原图…')

    def add_stations(self):
        names, _ = QFileDialog.getOpenFileNames(self, '添加棋盘站位，可多次添加不同目录', str(ROOT),
                                                '标定站位 (pose.json report.json)')
        for name in names:
            if Path(name) not in self.stations:
                self.stations.append(Path(name))
        self.refresh()

    def clear_stations(self):
        self.stations.clear()
        self.refresh()

    def solve_stations(self):
        self.start('solve', self.executor.submit(calibrate, list(self.stations)), '正在求解两机内参、外参和留出误差…')

    def use_model(self, path):
        self.model_path = path
        self.model_label.setText(path.parent.name + '/' + path.name)
        self.model_label.setToolTip(str(path))

    def select_model(self):
        name, _ = QFileDialog.getOpenFileName(self, '选择双目标定', str(ROOT / 'results' / 'calibration'),
                                              '双目标定 (stereo.json)')
        if name:
            self.use_model(Path(name))
            self.refresh()

    def make_cloud(self):
        self.start('cloud', self.executor.submit(reconstruct, self.pair_path, self.model_path,
                                                  self.method.currentData(), station=self.station), '正在匹配与三角化…')

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_path.parent)))

    def display(self, pair, overlays=None):
        for i, (gray, meta) in enumerate(pair):
            label = self.images[i]
            if overlays:
                preview, found, _ = overlays[i]
                image = preview.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            else:
                height, width = gray.shape
                scale = min(label.width() / width, label.height() / height, 1.)
                small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))),
                                   interpolation=cv2.INTER_AREA)
                h, w = small.shape
                image = QImage(small.data, w, h, small.strides[0], QImage.Format_Grayscale8)
            label.setPixmap(QPixmap.fromImage(image))
            title = f'相机 {"AB"[i]} · {meta["camera"]["serial"]} · 帧 {meta["frame_number"]}'
            if overlays:
                title += ' · 88/88' if found else ' · 未检出完整棋盘'
            self.names[i].setText(title)
        self.gap.setText(f'主机触发间隔 {trigger_gap(pair):.1f} ms')

    def finish(self, kind, result):
        if kind == 'search':
            for i, combo in enumerate(self.choices):
                previous = combo.currentData()
                combo.clear()
                for d in result:
                    combo.addItem(d['serial'], d['serial'])
                index = combo.findData(previous)
                combo.setCurrentIndex(index if index >= 0 else min(i, combo.count()-1))
            self.status.setText(f'找到 {len(result)} 台相机。请选择 A、B 的序列号。')
        elif kind == 'connect':
            self.connected = True
            self.live.setChecked(True)
            self.status.setText('双机已连接，保持目标静止后拍摄。')
        elif kind == 'close':
            self.connected = False
            self.status.setText('双机已断开。')
        elif kind == 'choose_station':
            path, names = result
            if not names:
                raise ValueError('没有完整的双机站位')
            if self.closing:
                return
            station, ok = QInputDialog.getItem(self, '打开双目站位', '站位', names, 0, False)
            if ok:
                self.load_station(path, station)
            else:
                self.status.setText('已取消选择站位。')
        elif kind in ('save', 'load'):
            self.pair_path, pair = result[:2]
            self.station = result[2] if kind == 'load' else None
            self.pair_label.setText(self.pair_path.parent.name + '/' + (self.station or self.pair_path.name))
            self.pair_label.setToolTip(str(self.pair_path))
            self.live.setChecked(False)
            self.display(pair)
            self.output_path = self.pair_path
            if (kind == 'save' and self.pair_path.name == 'pose.json' and not self.worker.demo
                    and self.pair_path not in self.stations):
                self.stations.append(self.pair_path)
            self.status.setText(f'当前图对：{self.pair_path}')
        elif kind == 'solve':
            path, report = result
            self.use_model(path)
            self.output_path = path
            worst = max(report['heldout_primary_pose_to_secondary_rms_px'])
            self.status.setText(f'拟合 {report["fit_count"]} 站，留出 {report["holdout_count"]} 站，'
                                f'基线 {report["baseline_mm"]:.2f} mm，留出站最大 RMS {worst:.3f} px。')
        elif kind == 'cloud':
            self.output_path, report = result
            self.status.setText(f'{report["points"]} 个三维点 · {report["frame_serial"]} 坐标系 · mm · {self.output_path}')

    def tick(self):
        if self.preview is not None and self.preview.done():
            try:
                pair, overlays = self.preview.result()
                if self.live.isChecked() and not self.job:
                    self.display(pair, overlays)
            except Exception as exc:
                self.live.setChecked(False)
                self.status.setText(str(exc))
            self.preview = None
            self.refresh()
        if self.job and self.job[1].done():
            kind, future = self.job
            self.job = None
            try:
                self.finish(kind, future.result())
            except Exception as exc:
                self.status.setText(f'操作失败：{exc}')
            self.refresh()
        if (not self.closing and self.isVisible() and self.connected and self.live.isChecked()
                and self.job is None and self.preview is None):
            self.preview = self.worker.scan_request('stereo_preview', corners=self.corners.isChecked())

    def set_closing(self):
        self.closing = True
        self.live.setChecked(False)
        self.executor.shutdown(wait=False)

