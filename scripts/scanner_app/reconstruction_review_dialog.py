"""Source-frame review with asynchronous integrity checks and exact stripe decisions."""
from bisect import bisect_right
from copy import deepcopy
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
                             QSizePolicy, QSpinBox, QSplitter, QScrollArea, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .reconstruction_review import REASONS, frame_vertex_boundaries, inspect_frame, reason_summary, review_frames
from .stripe_view import ProfilePlot, StripeView
from .task_control import TaskCancelled


class FrameReviewWorker(QThread):
    loaded = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, report, frame_id, manifest, generation, vertex, parent):
        super().__init__(parent)
        self.report, self.frame_id, self.manifest, self.generation = report, frame_id, manifest, generation
        self.vertex = vertex
        self.cancel_event = Event()

    def run(self):
        try:
            selection = {} if self.vertex is None else {'vertex': self.vertex}
            value = inspect_frame(self.report, self.frame_id, self.manifest, cancel_event=self.cancel_event, **selection)
            self.loaded.emit(self.generation, value)
        except TaskCancelled:
            pass
        except Exception as exc:
            self.failed.emit(self.generation, str(exc))


class ReconstructionReviewDialog(QDialog):
    PAGE_SIZE = 200

    def __init__(self, report, parent=None, *, measurement_vertices=()):
        super().__init__(parent)
        self.report = deepcopy(report)
        self.frames = review_frames(self.report)
        self.vertex_ends = frame_vertex_boundaries(self.report)
        if measurement_vertices and (not self.vertex_ends or len(measurement_vertices) > 2
                or any(type(value) is not int or not 0 <= value < self.vertex_ends[-1] for value in measurement_vertices)):
            raise ValueError('测量点编号与当前点云不符')
        self.stations = {row['frame_id']: row for row in self.report.get('scan_coverage', {}).get('stations', [])}
        self.worker = self.payload = self.manifest = None
        self.active_vertex = None
        self.generation = 0
        self.filtered_indices = []
        self.cancel_requested = False
        self.pending = self.pending_done = None
        self.setWindowTitle('重建逐帧检查' + (' · 演示数据' if report['source'] == 'demo' else ''))
        self.resize(1240, 860)
        self.setMinimumSize(900, 700)
        if parent:
            self.setPalette(parent.window().palette())
            self.setStyleSheet(parent.window().styleSheet())
        layout = QVBoxLayout(self)
        note = QLabel('核对原图完整性后，按报告参数复算条纹。点击图像可查看灰度剖面；不会修改原图或重建结果。')
        note.setWordWrap(True)
        layout.addWidget(note)
        tools = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.addItems(('全部帧', '未生成三维点', '存在剔除项'))
        self.filter.currentIndexChanged.connect(self.filter_frames)
        self.search = QLineEdit()
        self.search.setPlaceholderText('查找帧标识')
        self.search.textChanged.connect(self.filter_frames)
        self.relocate = QPushButton('重新定位原图会话…')
        self.relocate.clicked.connect(self.choose_manifest)
        tools.addWidget(self.filter)
        tools.addWidget(self.search, 1)
        tools.addWidget(self.relocate)
        layout.addLayout(tools)
        self.vertex_controls = []
        if self.vertex_ends and self.vertex_ends[-1]:
            vertex_row = QHBoxLayout()
            self.vertex_number = QSpinBox()
            self.vertex_number.setRange(0, self.vertex_ends[-1] - 1)
            self.vertex_number.setAccessibleName('原始 PLY 顶点编号（从 0 开始）')
            self.vertex_number.setKeyboardTracking(False)
            self.vertex_jump = QPushButton('定位原图')
            self.vertex_jump.clicked.connect(self.jump_to_vertex)
            vertex_row.addWidget(QLabel('原始 PLY 顶点编号（从 0 开始）'))
            vertex_row.addWidget(self.vertex_number)
            vertex_row.addWidget(self.vertex_jump)
            self.vertex_controls.extend((self.vertex_number, self.vertex_jump))
            for label, vertex in zip(('A', 'B'), measurement_vertices):
                button = QPushButton(f'定位 {label} 点')
                button.setToolTip(f'原始 PLY 顶点 {vertex}')
                button.clicked.connect(lambda checked=False, number=vertex: self.select_vertex(number))
                vertex_row.addWidget(button)
                self.vertex_controls.append(button)
            vertex_row.addStretch()
            layout.addLayout(vertex_row)
        pages = QHBoxLayout()
        self.page_summary = QLabel(); self.page_summary.setTextFormat(Qt.PlainText)
        self.previous_button = QPushButton('上一页'); self.next_button = QPushButton('下一页')
        self.page_number = QSpinBox(); self.page_number.setPrefix('第 '); self.page_number.setSuffix(' 页')
        self.page_number.setKeyboardTracking(False)
        self.previous_button.clicked.connect(lambda: self.page_number.setValue(self.page_number.value()-1))
        self.next_button.clicked.connect(lambda: self.page_number.setValue(self.page_number.value()+1))
        self.page_number.valueChanged.connect(self.render_page)
        pages.addWidget(self.page_summary, 1)
        for control in (self.previous_button, self.page_number, self.next_button): pages.addWidget(control)
        layout.addLayout(pages)
        splitter = QSplitter()
        splitter.setHandleWidth(10)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('帧', '状态', '三维点', '条纹点'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumWidth(260)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.select_frame)
        splitter.addWidget(self.table)
        right = QWidget()
        view_layout = QVBoxLayout(right)
        view_layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel('选择一帧查看原图')
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        view_layout.addWidget(self.summary)
        self.vertex_info = QLabel()
        self.vertex_info.setTextFormat(Qt.PlainText)
        self.vertex_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.vertex_info.setWordWrap(True)
        self.vertex_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.vertex_info.hide()
        view_layout.addWidget(self.vertex_info)
        controls = QHBoxLayout()
        self.overlay = QCheckBox('显示条纹与剔除峰')
        self.overlay.setChecked(True)
        self.view = StripeView()
        self.overlay.toggled.connect(self.view.show_overlay)
        controls.addWidget(self.overlay)
        fit = QPushButton('适配窗口')
        fit.clicked.connect(self.view.fit)
        actual = QPushButton('100%')
        actual.clicked.connect(self.view.actual_size)
        controls.addStretch()
        controls.addWidget(fit)
        controls.addWidget(actual)
        view_layout.addLayout(controls)
        view_layout.addWidget(self.view, 1)
        legend = QLabel('绿：通过　红：过曝　紫：多峰　黄：边缘　灰：低对比度\n滚轮缩放 · 拖动平移 · 蓝框：处理 ROI')
        legend.setWordWrap(True)
        view_layout.addWidget(legend)
        self.profile_info = QLabel('点击 ROI 内的像素查看对应剖面；曲线黄线为背景加最小对比度。')
        self.profile_info.setWordWrap(True)
        self.profile_info.setTextFormat(Qt.PlainText)
        self.profile_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        view_layout.addWidget(self.profile_info)
        self.plot = ProfilePlot()
        view_layout.addWidget(self.plot)
        self.view.pixel_selected.connect(self.select_pixel)
        self.detail_scroll = QScrollArea(); self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setFrameShape(QScrollArea.NoFrame); self.detail_scroll.setWidget(right)
        splitter.addWidget(self.detail_scroll)
        splitter.setSizes([320, 880])
        layout.addWidget(splitter, 1)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.status)
        close = QPushButton('关闭')
        close.clicked.connect(self.reject)
        bottom = QHBoxLayout()
        self.reload_button = QPushButton('重新读取所选帧')
        self.reload_button.clicked.connect(self.select_frame)
        self.cancel_button = QPushButton('取消读取')
        self.cancel_button.clicked.connect(self.cancel_read)
        bottom.addWidget(self.reload_button); bottom.addWidget(self.cancel_button)
        bottom.addStretch()
        bottom.addWidget(close)
        layout.addLayout(bottom)
        initial = None
        if measurement_vertices:
            vertex = measurement_vertices[0]
            self.active_vertex = vertex
            self.vertex_number.setValue(vertex)
            initial = bisect_right(self.vertex_ends, vertex)
        self.filter_frames(selected=initial)

    def select_vertex(self, vertex):
        self.vertex_number.setValue(vertex)
        self.jump_to_vertex()

    def jump_to_vertex(self):
        if self.pending_done is not None:
            return
        self.active_vertex = self.vertex_number.value()
        index = bisect_right(self.vertex_ends, self.active_vertex)
        if index not in self.filtered_indices:
            self.search.blockSignals(True)
            self.filter.blockSignals(True)
            self.search.clear()
            self.filter.setCurrentIndex(0)
            self.filter.blockSignals(False)
            self.search.blockSignals(False)
            self.filter_frames(selected=index)
            return
        page = self.filtered_indices.index(index) // self.PAGE_SIZE + 1
        self.page_number.blockSignals(True)
        self.page_number.setValue(page)
        self.page_number.blockSignals(False)
        self.render_page(selected=index)

    def selected_index(self):
        row = self.table.currentRow()
        return self.table.item(row, 0).data(Qt.UserRole) if row >= 0 and self.table.selectedItems() else None

    def refresh_actions(self):
        open_window = self.pending_done is None
        self.reload_button.setEnabled(open_window and self.worker is None and self.selected_index() is not None)
        self.cancel_button.setEnabled(open_window and self.worker is not None and not self.cancel_requested)
        for control in (self.filter, self.search, self.relocate, self.table, self.page_number, *self.vertex_controls):
            control.setEnabled(open_window)
        self.previous_button.setEnabled(open_window and self.page_number.value() > 1)
        self.next_button.setEnabled(open_window and self.page_number.value() < self.page_number.maximum())

    def filter_frames(self, *, selected=None):
        if self.pending_done is not None: return
        if selected is None:
            selected = self.selected_index()
        query, kind = self.search.text().strip().lower(), self.filter.currentIndex()
        self.filtered_indices = [i for i, frame in enumerate(self.frames)
            if query in frame['frame_id'].lower()
            and (kind != 1 or not frame['vertex_count'])
            and (kind != 2 or frame['vertex_count'] < frame['profiles'])]
        self.page_number.blockSignals(True)
        self.page_number.setRange(1, max(1, (len(self.filtered_indices)+self.PAGE_SIZE-1)//self.PAGE_SIZE))
        self.page_number.setValue(self.filtered_indices.index(selected)//self.PAGE_SIZE+1
                                  if selected in self.filtered_indices else 1)
        self.page_number.blockSignals(False)
        self.render_page(selected=selected)

    def render_page(self, value=None, *, selected=None):
        if self.pending_done is not None: return
        self.invalidate(); self.cancel_requested = False
        start = (self.page_number.value()-1)*self.PAGE_SIZE
        indices = self.filtered_indices[start:start+self.PAGE_SIZE]
        self.table.blockSignals(True)
        self.table.clearSelection(); self.table.setRowCount(len(indices))
        for row, index in enumerate(indices):
            frame = self.frames[index]
            for column, text in enumerate((str(index+1), '有效' if frame['vertex_count'] else '无有效点',
                                           str(frame['vertex_count']), str(frame['stripe_points']))):
                item = QTableWidgetItem(text); item.setData(Qt.UserRole, index)
                item.setToolTip(frame['frame_id']+'\n'+reason_summary(frame))
                self.table.setItem(row, column, item)
        if indices:
            self.table.selectRow(indices.index(selected) if selected in indices else 0)
        self.table.blockSignals(False)
        self.page_summary.setText(f'共 {len(self.frames):,} 帧 · 符合 {len(self.filtered_indices):,} 帧 · 每页最多 {self.PAGE_SIZE} 帧')
        if indices:
            self.select_frame()
        else:
            self.summary.setText('未选择帧')
            self.status.setText('没有符合筛选条件的帧')
        self.refresh_actions()

    def cancel_read(self):
        if self.worker is None or self.pending_done is not None: return
        self.invalidate(); self.cancel_requested = True
        self.status.setText('已请求取消，等待当前读取或条纹计算返回。')
        self.refresh_actions()

    def invalidate(self):
        self.generation += 1
        self.pending, self.payload = None, None
        self.view.clear()
        self.vertex_info.hide()
        self.plot.clear()
        self.profile_info.setText('点击 ROI 内的像素查看对应剖面。')
        if self.worker:
            self.worker.cancel_event.set()

    def select_frame(self):
        index = self.selected_index()
        if index is None or self.pending_done is not None: return
        self.invalidate(); self.cancel_requested = False
        frame = self.frames[index]
        if self.active_vertex is not None and bisect_right(self.vertex_ends, self.active_vertex) != index:
            self.active_vertex = None
        station = self.stations.get(frame['frame_id'])
        station_text = ''
        if station:
            source = '合成' if self.report['source'] == 'demo' else '实测'
            station_text = (f"第 {station['station']} 站 · 目标 {station['target_deg']:g}°"
                            f" · 采集时{source} {station['measured_deg']:g}°\n")
        if 'reconstruction_angle_deg' in frame:
            from .rotary_geometry import ANGLE_INPUT_LABELS
            label = ANGLE_INPUT_LABELS[frame['reconstruction_angle_input']]
            station_text += f"重建使用 {frame['reconstruction_angle_deg']:g}° · {label}\n"
        if self.vertex_ends is not None and frame['vertex_count']:
            end = self.vertex_ends[index]
            station_text += f"原始 PLY 顶点 {end - frame['vertex_count']}–{end - 1}（从 0 开始）\n"
        self.summary.setText(f"帧 {index + 1} · 三维点 {frame['vertex_count']} / 条纹点 {frame['stripe_points']}\n"
                             + (f"激光 {frame['laser_id']}\n" if 'laser_id' in frame else '')
                             + station_text + reason_summary(frame))
        self.summary.setToolTip(frame['frame_id'])
        self.pending = (frame['frame_id'], self.manifest, self.generation, self.active_vertex)
        self.status.setText('正在核对清单、原图哈希与条纹统计…')
        self.start_pending()
        self.refresh_actions()

    def start_pending(self):
        if self.worker is not None or self.pending is None or self.pending_done is not None:
            return
        key, manifest, generation, vertex = self.pending
        self.pending = None
        worker = FrameReviewWorker(self.report, key, manifest, generation, vertex, self)
        self.worker = worker
        worker.loaded.connect(self.loaded)
        worker.failed.connect(self.failed)
        worker.finished.connect(self.worker_finished)
        worker.start()
        self.refresh_actions()

    def loaded(self, generation, payload):
        if generation != self.generation or self.pending_done is not None:
            return
        self.payload = payload
        self.view.set_frame(payload['gray'], payload['profile'], payload['details'])
        if 'vertex_pixel' in payload:
            x, y = payload['vertex_pixel']
            self.view.mark_vertex((x, y))
            self.vertex_info.setText(f"顶点 {payload['vertex']:,} · 原图像素 x={x:.3f}, y={y:.3f}")
            self.vertex_info.setToolTip('坐标原点为原图左上角的像素中心')
            self.vertex_info.show()
        elif 'vertex_error' in payload:
            error = payload['vertex_error']
            self.vertex_info.setText(f"顶点 {payload['vertex']:,} 的像素未定位 · {error[:350]}")
            self.vertex_info.setToolTip(error)
            self.vertex_info.show()
        self.status.setText('原图哈希通过，复算条纹统计与报告一致。' if payload['replay_matches'] else
                            '原图哈希通过；当前算法复算统计与报告不同，叠加仅供排查，不代表原重建时的条纹。')
        self.status.setToolTip(str(payload['differences']) if payload['differences'] else payload['manifest_path'])

    def failed(self, generation, error):
        if generation == self.generation and self.pending_done is None:
            self.status.setText('原图未载入：' + error[:500] + '；可重新读取或重新定位会话。')
            self.status.setToolTip(error)

    def worker_finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.pending_done is not None:
            super().done(self.pending_done)
        else:
            if self.cancel_requested: self.status.setText('读取已取消，可重新读取所选帧。')
            self.start_pending()
            self.refresh_actions()

    def choose_manifest(self):
        if self.pending_done is not None: return
        filename, _ = QFileDialog.getOpenFileName(self, '选择原图会话的采集清单', '', '采集清单 (*.jsonl)')
        if filename:
            self.manifest = filename
            self.select_frame()

    def select_pixel(self, px, py):
        if self.payload is None:
            return
        payload = self.payload
        profile, gray = payload['profile'], payload['gray']
        x, y, w, h = profile['roi']
        if not x <= px < x + w or not y <= py < y + h:
            self.profile_info.setText(f'像素 ({px}, {py}) = {gray[py, px]} DN，位于处理 ROI 外')
            self.plot.clear()
            return
        rows = profile['scan_axis'] == 'rows'
        index = py - y if rows else px - x
        detail = payload['details'][index]
        values = gray[py, x:x + w] if rows else gray[y:y + h, px]
        self.plot.set_profile(values, detail, x if rows else y, profile['min_contrast'], 0 if rows else 1)
        self.view.select_profile(profile, index)
        self.profile_info.setText(f"像素 ({px}, {py}) = {gray[py, px]} DN · {REASONS[detail['status']]}\n"
                                  f"峰值 {detail['peak_value']:g} · 背景 {detail['background']:g} · "
                                  f"对比度 {detail['contrast']:g} / 要求 {profile['min_contrast']:g} DN")

    def done(self, result):
        if self.worker is not None:
            if self.pending_done is None: self.pending_done = result
            self.pending = None
            self.worker.cancel_event.set()
            self.status.setText('正在结束原图读取…')
            self.refresh_actions()
            return
        super().done(result)

    def reject(self):
        self.done(QDialog.Rejected)

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
