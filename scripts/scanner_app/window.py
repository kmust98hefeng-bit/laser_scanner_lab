"""Scanner desktop UI. Hardware connection and movement are explicit actions."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, QUrl, QItemSelectionModel
from PyQt5.QtGui import QColor, QDesktopServices, QFont
from PyQt5.QtWidgets import (
    QApplication, QAbstractItemView, QButtonGroup, QCheckBox, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
    QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QTabWidget, QVBoxLayout, QWidget)

from .core import ROOT, SessionStore, run_id, utc_now
from .laser_calibration_page import LaserCalibrationPage
from .axis_calibration_page import AxisCalibrationPage
from .reconstruction_page import ReconstructionPage
from .scan_page import ScanPage
from .session_catalog_ui import SessionCatalogController
from .services import CameraWorker, StageWorker, AnalysisWorker
from .calibration_workflow import WorkflowService
from .calibration_workflow_page import CalibrationWorkflowPage, DeviceLeaseCoordinator
from .device_health import stage_connection_text
from .task_progress import TaskProgress
from .servo_monitor import ServoMonitorPage, VerifiedMotionControls
from .widgets import ACCENT, Card, WrappingCard, Histogram, PreviewCanvas, PreviewControls, StageDial, StatCard, text_label
from .themes import THEMES, apply_theme, label_style, nav_icon
from luma_runtime import APP_VERSION, build_info, launch_command, save_preferences



def button(text, callback=None, kind=None):
    widget = QPushButton(text)
    if kind: widget.setObjectName(kind)
    if callback: widget.clicked.connect(callback)
    widget.setCursor(Qt.PointingHandCursor)
    return widget


def badge(text, color=ACCENT):
    label = QLabel(text)
    label.setObjectName("badge")
    label_style(label, f"color:{color}; font-size:8pt;")
    return label


def spin(minimum, maximum, value, decimals=0, suffix=""):
    widget = QDoubleSpinBox() if decimals else QSpinBox()
    widget.setRange(minimum, maximum)
    if decimals: widget.setDecimals(decimals)
    widget.setValue(value)
    widget.setSuffix(suffix)
    return widget


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    widget.verticalHeader().setVisible(False)
    widget.setAlternatingRowColors(True)
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    return widget


class Workbench(QMainWindow):
    PAGE_NAMES = ('设备工作台', '标定工作室', '采集记录', '诊断与设置', '伺服上位机', '点云重建', '扫描任务', '双目工作台')
    RECONSTRUCTION_INDEX = 5

    def __init__(self, demo=False, theme=None, *, persist_work=False, recovery_root=None):
        super().__init__()
        self.demo = demo
        self.setWindowTitle("Luma · 线激光扫描工作台" + (" · 演示模式" if demo else ""))
        self.resize(1560, 980)
        self.setMinimumSize(1100, 720)
        try:
            preferences = json.loads((ROOT / "configs" / "workbench.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            preferences = {}
        self.theme_name = theme or preferences.get("theme", "light")
        if self.theme_name not in THEMES:
            self.theme_name = "light"
        self.theme_colors = THEMES[self.theme_name]
        self.sessions = SessionStore()
        self.current_gray = None
        self.current_metadata = {}
        self.latest_camera_metadata = {}
        self.viewing_record = False
        self.camera_state = {"connected": False, "live": False}
        self.stage_state = {"connected": False, "busy": False}
        self.calibration_records = []
        self.calibration_holdout = set()
        from .dataset_history import DatasetHistory
        self.dataset_history = DatasetHistory()
        self.logs = []
        self.log_total = 0
        self.log_truncated = 0
        self.log_view_snapshot = None
        self.runtime_build = build_info()
        self.diagnostic_export_worker = None
        self.analysis = None
        self.analysis_image = None
        self.analysis_frame_from_camera = False
        self.frame_times = []
        self.closing = False
        self.last_calibration = None
        self.intrinsics_file_problem = False
        self.intrinsics_context_revision = 0
        self.intrinsics_context_key = None
        self.intrinsics_context_state = 'none'
        self.calibration_workflow_service = WorkflowService(root=ROOT, demo=demo, hardware_allowed=not demo)
        self.device_lease = DeviceLeaseCoordinator(self.calibration_workflow_service)
        self.stage = StageWorker(demo)
        self.camera = CameraWorker(self.sessions, self.stage.snapshot, demo)
        self.stage.device_lease = self.camera.device_lease = self.device_lease
        self.build()
        from .image_review import ImageReviewController
        self.image_review = ImageReviewController(self)
        from .camera_settings_ui import CameraSettingsController
        self.camera_settings = CameraSettingsController(self)
        from .capture_ui import CaptureController
        self.capture_control = CaptureController(self)
        self.capture_check_dialog = None
        self.set_theme(self.theme_name, persist=False)
        self.camera.frame.connect(self.on_frame)
        self.camera.state.connect(self.on_camera_state)
        self.camera.discovery_completed.connect(self.on_camera_discovery)
        self.camera.saved.connect(self.on_saved)
        self.camera.session_created.connect(self.on_session_created)
        self.camera.message.connect(self.log)
        self.stage.state.connect(self.on_stage_state)
        self.stage.ports.connect(self.on_ports)
        self.stage.message.connect(self.log)
        self.stage.completed.connect(self.on_stage_completed)
        self.camera.start()
        self.stage.start()
        self.stage.submit("enumerate")
        self.log("info", "演示模式：图像、转台状态和运动均为模拟，不访问硬件" if demo else
                 "硬件模式：设备尚未连接。选择设备后连接；转台启动前会验证通信。")
        self.refresh_sessions()
        self.refresh_controls()
        if demo:
            QTimer.singleShot(100, self.start_demo)
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        self.update_clock()
        self.work_document = None
        self.discard_recovery_on_close = False
        if persist_work:
            from .work_document_ui import WorkDocumentController
            self.work_document = WorkDocumentController(self, recovery_root)

    def build(self):
        shell = QWidget()
        shell.setObjectName("shell")
        outer = QHBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(shell)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(230)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 28, 16, 22)
        side.setSpacing(8)
        side.addWidget(text_label("Luma", 30, "#f0f6ff", True))
        side.addWidget(text_label("Scanner Studio", 9, "#6d839c"))
        side.addSpacing(20)
        side.addWidget(text_label("工作空间", 8, "#60768f"))
        self.nav = QButtonGroup(self)
        self.nav.setExclusive(True)
        for index, name in enumerate(self.PAGE_NAMES):
            item = button("  " + name, kind="nav")
            item.setCheckable(True)
            item.clicked.connect(lambda checked, i=index: self.switch_page(i))
            self.nav.addButton(item, index)
            side.addWidget(item)
        side.addStretch()
        side.addWidget(text_label("外观", 8, "#60768f"))
        appearance = QFrame()
        appearance.setObjectName("appearance")
        appearance_box = QHBoxLayout(appearance)
        appearance_box.setContentsMargins(4, 4, 4, 4)
        appearance_box.setSpacing(3)
        self.theme_buttons = QButtonGroup(self)
        self.theme_buttons.setExclusive(True)
        for index, (name, caption) in enumerate([("light", "云雾白"), ("dark", "深空灰")]):
            choice = button(caption, kind="appearance")
            choice.setCheckable(True)
            choice.clicked.connect(lambda checked, value=name: self.set_theme(value))
            self.theme_buttons.addButton(choice, index)
            appearance_box.addWidget(choice)
        side.addWidget(appearance)
        side.addSpacing(12)
        mode = Card()
        mode.box.setContentsMargins(12, 12, 12, 12)
        mode.box.addWidget(text_label("●  演示模式" if self.demo else "●  本地硬件模式", 9,
                                      "#f2bf73" if self.demo else ACCENT, True))
        mode.setToolTip("所有数据均为模拟，与真实采集分开保存" if self.demo else
                        "设备由你手动连接，原图与记录保存在项目内")
        side.addWidget(mode)
        side.addSpacing(12)
        side.addWidget(text_label("LASER SCANNER LAB\n桌面线激光三维扫描", 8, "#60758e"))
        outer.addWidget(sidebar)
        main = QVBoxLayout()
        main.setContentsMargins(24, 21, 24, 18)
        main.setSpacing(17)
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        self.page_title = text_label("设备工作台", 21, "#f0f6ff", True)
        self.page_subtitle = text_label("调整视野，观察信号，留住每一次采集。", 9)
        title_box.addWidget(self.page_title)
        title_box.addWidget(self.page_subtitle)
        header.addLayout(title_box)
        header.addStretch()
        self.camera_badge = badge("相机 · 未连接", "#94a7bc")
        self.stage_badge = badge("转台 · 未连接", "#94a7bc")
        header.addWidget(self.camera_badge)
        header.addWidget(self.stage_badge)
        self.global_stop = button("■ 停止并撤能", self.stop_stage, "danger")
        self.global_stop.setToolTip("软件停止依赖串口通信；不能替代物理急停")
        header.addWidget(self.global_stop)
        header.addSpacing(8)
        self.capture_button = button("＋  采集原图", self.capture, "primary")
        self.capture_button.setObjectName("primary")
        header.addWidget(self.capture_button)
        main.addLayout(header)
        if self.demo:
            demo_banner = badge("DEMO  /  当前为界面演示，预览与设备状态均为模拟。真实硬件请使用硬件窗口。", "#f1c17e")
            main.addWidget(demo_banner)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.build_workspace())
        self.pages.addWidget(self.build_calibration())
        self.pages.addWidget(self.build_sessions())
        self.pages.addWidget(self.build_diagnostics())
        self.servo_monitor = ServoMonitorPage(self.stage)
        monitor_seconds = self.servo_monitor.motion_controls.seconds
        self.stage_seconds.valueChanged.connect(monitor_seconds.setValue)
        monitor_seconds.valueChanged.connect(self.stage_seconds.setValue)
        monitor_scroll = QScrollArea()
        monitor_scroll.setWidgetResizable(True)
        monitor_scroll.setWidget(self.servo_monitor)
        self.pages.addWidget(monitor_scroll)
        self.reconstruction_page = ReconstructionPage(current_axis=lambda: self.axis_calibration_page.result)
        self.reconstruction_page.completed.connect(self.on_reconstruction_completed)
        self.reconstruction_page.failed.connect(lambda error: self.log('error', '重建失败 · ' + error))
        reconstruction_scroll = QScrollArea()
        reconstruction_scroll.setWidgetResizable(True)
        reconstruction_scroll.setWidget(self.reconstruction_page)
        self.pages.addWidget(reconstruction_scroll)
        self.scan_page = ScanPage(self.camera, self.demo)
        self.scan_page.message.connect(self.log)
        self.scan_page.busy_changed.connect(self.refresh_controls)
        self.scan_page.use_manifest.connect(self.use_scan_manifest)
        scan_scroll = QScrollArea()
        scan_scroll.setWidgetResizable(True)
        scan_scroll.setWidget(self.scan_page)
        self.pages.addWidget(scan_scroll)
        from .stereo_page import StereoPage
        self.stereo_page = StereoPage(self.camera, lambda: self.sdk_path.text().strip())
        stereo_scroll = QScrollArea()
        stereo_scroll.setWidgetResizable(True)
        stereo_scroll.setWidget(self.stereo_page)
        self.pages.addWidget(stereo_scroll)
        main.addWidget(self.pages, 1)
        footer = QHBoxLayout()
        self.footer_session = text_label("会话将在首次采集时创建", 8, "#7389a1")
        self.clock_label = text_label("", 8, "#7389a1")
        self.footer_session.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.footer_session, 1)
        footer.addStretch()
        self.recovery_status = text_label('自动恢复未启用', 8, '#7389a1')
        footer.addWidget(self.recovery_status)
        footer.addWidget(self.clock_label)
        main.addLayout(footer)
        outer.addLayout(main, 1)
        self.nav.button(0).setChecked(True)

    def build_workspace(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        metrics = QHBoxLayout()
        self.stat_frame = StatCard("原始图像", "—", "px", "等待相机图像")
        self.stat_brightness = StatCard("平均灰度", "—", "DN", "全图统计 · 8 bit")
        self.stat_saturation = StatCard("饱和像素", "—", "%", "灰度255的像素比例", "#efbd75")
        self.stat_captures = StatCard("本次会话", "0", "张", "无损PNG + 参数记录")
        for card in [self.stat_frame, self.stat_brightness, self.stat_saturation, self.stat_captures]:
            metrics.addWidget(card)
        layout.addLayout(metrics)
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_box = QVBoxLayout(left)
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.setSpacing(12)
        preview = WrappingCard()
        preview.box.setContentsMargins(14, 13, 14, 11)
        toolbar = QHBoxLayout()
        toolbar.addWidget(text_label("实时视野", 12, "#eff6ff", True))
        self.live_label = text_label("○  待连接", 8, "#8196ae")
        toolbar.addWidget(self.live_label)
        toolbar.addStretch()
        self.canvas = PreviewCanvas()
        self.canvas.roi_changed.connect(self.on_roi)
        overlays = QHBoxLayout()
        for name, attribute in [("十字线", "crosshair"), ("网格", "grid"), ("ROI", "roi_mode")]:
            toggle = QToolButton()
            toggle.setText(name)
            toggle.setCheckable(True)
            toggle.toggled.connect(lambda checked, attr=attribute: self.toggle_overlay(attr, checked))
            overlays.addWidget(toggle)
        clear_roi = button("清除ROI", self.canvas.clear_roi)
        clear_roi.setToolTip("仅清除分析区域，不裁剪或修改原图")
        overlays.addWidget(clear_roi)
        overlays.addStretch()
        preview.box.addLayout(toolbar)
        preview.box.addLayout(overlays)
        preview.box.addWidget(self.canvas, 1)
        self.preview_controls = PreviewControls(self.canvas)
        preview.box.addWidget(self.preview_controls)
        self.image_review_status = QLabel(); self.image_review_status.setWordWrap(True)
        self.image_review_status.setTextFormat(Qt.PlainText)
        self.image_review_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.image_review_status.hide()
        review_row = QHBoxLayout(); review_row.addWidget(self.image_review_status, 1)
        self.cancel_image_review_button = button('取消读取', lambda: self.image_review.cancel())
        self.cancel_image_review_button.hide(); review_row.addWidget(self.cancel_image_review_button)
        preview.box.addLayout(review_row)
        image_footer = QHBoxLayout()
        self.frame_label = text_label("MONO8  ·  RAW", 8, "#7d93ad")
        self.frame_label.setWordWrap(False)
        self.frame_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.roi_label = text_label("ROI 未设置", 8, "#7d93ad")
        image_footer.addWidget(self.frame_label, 1)
        image_footer.addWidget(self.roi_label)
        preview.box.addLayout(image_footer)
        left_box.addWidget(preview, 1)
        thumbnails = WrappingCard()
        thumbnails.box.setContentsMargins(14, 10, 14, 10)
        row = QHBoxLayout()
        row.addWidget(text_label("最近采集", 9, "#cad9e9", True))
        row.addStretch()
        self.add_to_calibration = QCheckBox("同时加入标定数据集")
        row.addWidget(self.add_to_calibration)
        thumbnails.box.addLayout(row)
        laser_row = QHBoxLayout()
        self.capture_laser = QComboBox()
        self.capture_laser.setAccessibleName('本次采集激光状态')
        for label, value in (('激光状态未记录', None), ('关光', 'off'), ('单路开光', 'on')):
            self.capture_laser.addItem(label, value)
        self.capture_laser.setToolTip('记录操作者确认的光源状态。此选项用于标注原图。')
        self.capture_laser_id = QLineEdit('line_1')
        self.capture_laser_id.setAccessibleName('本次采集激光编号')
        self.capture_laser_id.setMaxLength(64)
        self.capture_laser_id.setPlaceholderText('激光编号')
        self.capture_laser_id.hide()
        self.capture_laser.currentIndexChanged.connect(
            lambda: self.capture_laser_id.setVisible(self.capture_laser.currentData() == 'on'))
        laser_row.addWidget(self.capture_laser)
        laser_row.addWidget(self.capture_laser_id, 1)
        thumbnails.box.addLayout(laser_row)
        self.capture_status = QLabel('点击“采集原图”会触发新帧；预览图不会自动保存。')
        self.capture_status.setTextFormat(Qt.PlainText); self.capture_status.setWordWrap(True)
        self.capture_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        thumbnails.box.addWidget(self.capture_status)
        self.capture_error = QPlainTextEdit(); self.capture_error.setReadOnly(True)
        self.capture_error.setMaximumHeight(100); self.capture_error.hide()
        self.capture_error.setAccessibleName('最近一次手动采集失败详情')
        thumbnails.box.addWidget(self.capture_error)
        self.capture_audit_button = button('检查本次会话文件', self.audit_capture_session)
        self.capture_audit_button.hide()
        thumbnails.box.addWidget(self.capture_audit_button)
        self.thumbnail_box = QHBoxLayout()
        self.thumbnail_empty = text_label("采集后可在这里回看原图。显示叠加层不会写入原图。", 8, "#70869f")
        self.thumbnail_box.addWidget(self.thumbnail_empty)
        self.thumbnail_box.addStretch()
        thumbnails.box.addLayout(self.thumbnail_box)
        left_box.addWidget(thumbnails)
        split.addWidget(left)
        self.device_tabs = QTabWidget()
        self.device_tabs.setMinimumWidth(360)
        for title, card in [("相机", self.build_camera_card()), ("转台", self.build_stage_card())]:
            scrolling = QScrollArea()
            scrolling.setWidgetResizable(True)
            container = QWidget()
            container.setObjectName("control_surface")
            box = QVBoxLayout(container)
            box.setContentsMargins(0, 0, 0, 0)
            box.addWidget(card)
            box.addStretch()
            scrolling.setWidget(container)
            self.device_tabs.addTab(scrolling, title)
        split.addWidget(self.device_tabs)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([860, 360])
        layout.addWidget(split, 1)
        bottom = Card()
        bottom.box.setContentsMargins(14, 10, 14, 10)
        row = QHBoxLayout()
        row.addWidget(text_label("运行日志", 9, "#c9d8e9", True))
        row.addStretch()
        self.toast_label = text_label("准备就绪", 8, ACCENT)
        row.addWidget(self.toast_label)
        bottom.box.addLayout(row)
        self.small_log = QPlainTextEdit()
        self.small_log.setReadOnly(True)
        self.small_log.setMaximumBlockCount(300)
        self.small_log.setFixedHeight(67)
        bottom.box.addWidget(self.small_log)
        bottom.setMaximumHeight(122)
        layout.addWidget(bottom)
        self.workspace_scroll = QScrollArea()
        self.workspace_scroll.setWidgetResizable(True)
        self.workspace_scroll.setWidget(page)
        return self.workspace_scroll

    def build_camera_card(self):
        card = Card("01  相机", "软件触发预览 · 原始黑白图像")
        row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.camera_combo.setMinimumWidth(80)
        self.camera_combo.currentTextChanged.connect(self.camera_combo.setToolTip)
        self.camera_combo.addItem("搜索并选择相机", "")
        row.addWidget(self.camera_combo, 1)
        self.camera_search_button = button('搜索', self.enumerate_cameras)
        row.addWidget(self.camera_search_button)
        card.box.addLayout(row)
        self.camera_search_pending = False
        self.last_camera_discovery = None
        self.camera_discovery_label = QLabel()
        self.camera_discovery_label.setWordWrap(True)
        self.camera_discovery_label.setTextFormat(Qt.PlainText)
        self.camera_discovery_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.camera_discovery_label.hide()
        card.box.addWidget(self.camera_discovery_label)
        self.camera_discovery_button = button('查看搜索详情…', self.show_camera_discovery)
        self.camera_discovery_button.hide()
        card.box.addWidget(self.camera_discovery_button)
        card.box.addWidget(button("打开双目工作台", lambda: self.switch_page(7)))
        row = QHBoxLayout()
        self.camera_connect_button = button("连接相机", self.connect_camera)
        self.live_button = button("暂停预览", self.toggle_live)
        row.addWidget(self.camera_connect_button)
        row.addWidget(self.live_button)
        card.box.addLayout(row)
        form = QFormLayout()
        form.setSpacing(9)
        self.exposure = spin(1, 1000000, 2000, 3, " μs")
        self.gain = spin(0, 48, 0, 3, " dB")
        form.addRow("曝光时间", self.exposure)
        form.addRow("模拟增益", self.gain)
        card.box.addLayout(form)
        self.camera_parameters_button = button("应用曝光与增益", self.apply_camera_parameters)
        card.box.addWidget(self.camera_parameters_button)
        self.camera_settings_label = QLabel('相机未连接 · 输入用于下次连接')
        self.camera_settings_label.setWordWrap(True)
        self.camera_settings_label.setTextFormat(Qt.PlainText)
        self.camera_settings_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        card.box.addWidget(self.camera_settings_label)
        self.camera_ranges_label = QLabel('连接后读取设备范围')
        self.camera_ranges_label.setWordWrap(True)
        self.camera_ranges_label.setTextFormat(Qt.PlainText)
        self.camera_ranges_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        card.box.addWidget(self.camera_ranges_label)
        presets = QGridLayout()
        self.camera_preset_load_button = button('载入参数…', lambda: self.camera_settings.choose_load())
        self.camera_preset_save_button = button('保存参数…', lambda: self.camera_settings.choose_save())
        self.camera_defaults_button = button('默认输入', lambda: self.camera_settings.defaults())
        self.camera_read_parameters_button = button('读取当前参数', lambda: self.camera_settings.request('read_parameters'))
        self.camera_use_readback_button = button('使用读回值', lambda: self.camera_settings.use_readback())
        presets.addWidget(self.camera_preset_load_button, 0, 0)
        presets.addWidget(self.camera_preset_save_button, 0, 1)
        presets.addWidget(self.camera_read_parameters_button, 1, 0)
        presets.addWidget(self.camera_use_readback_button, 1, 1)
        presets.addWidget(self.camera_defaults_button, 2, 0, 1, 2)
        card.box.addLayout(presets)
        self.camera_capture_check_button = button('连续采集验收…', self.open_camera_capture_check)
        card.box.addWidget(self.camera_capture_check_button)
        self.histogram = Histogram()
        card.box.addWidget(self.histogram)
        row = QHBoxLayout()
        row.addWidget(text_label("0", 8, "#6d829c"))
        row.addStretch()
        row.addWidget(text_label("灰度分布  /  对数显示", 8, "#6d829c"))
        row.addStretch()
        row.addWidget(text_label("255", 8, "#6d829c"))
        card.box.addLayout(row)
        return card

    def build_stage_card(self):
        card = Card("转台", "YX-P100S · RS-485")
        card.box.setContentsMargins(14, 12, 14, 12)
        card.box.setSpacing(7)
        row = QHBoxLayout()
        self.port_combo = QComboBox()
        self.port_combo.addItem("选择串口", "")
        row.addWidget(self.port_combo, 1)
        row.addWidget(button("刷新", lambda: self.stage.submit("enumerate")))
        card.box.addLayout(row)
        self.stage_connect_button = button("连接转台", self.connect_stage)
        self.stage_prepare_button = button("读取状态", lambda: self.stage.submit("inspect"))
        self.stage_prepare_button.setToolTip("读取当前模式、电机位置、速度、使能和报警")
        connection = QHBoxLayout()
        connection.addWidget(self.stage_connect_button, 1)
        connection.addWidget(self.stage_prepare_button)
        card.box.addLayout(connection)
        self.stage_controls = VerifiedMotionControls(self.stage, self.stop_stage)
        self.stage_rpm = self.stage_controls.rpm
        self.stage_direction = self.stage_controls.direction
        self.stage_seconds = self.stage_controls.seconds
        self.stage_forward_button = self.stage_move_button = self.stage_controls.forward_button
        self.stage_reverse_button = self.stage_controls.reverse_button
        self.stage_qualify_button = self.stage_controls.qualify_button
        self.stage_stop_button = self.stage_controls.stop_button
        self.stage_mode_selector = self.stage_controls.mode_selector
        self.stage_mode_apply_button = self.stage_controls.mode_apply_button
        self.dial = StageDial()
        self.dial.setFixedHeight(95)
        self.dial.demo = self.demo
        status = QHBoxLayout()
        self.stage_speed_label = text_label("速度  — rpm", 9, "#d1dfec")
        self.stage_alarm_label = text_label("报警  —", 9, "#93a7bd")
        status.addWidget(self.stage_speed_label)
        status.addStretch()
        status.addWidget(self.stage_alarm_label)
        card.box.addLayout(status)
        self.stage_note = text_label("连接后读取真实状态；输出角度暂未标定。", 8, "#d4ae76")
        self.stage_note.setWordWrap(True)
        card.box.addWidget(self.stage_note)
        card.box.addWidget(self.stage_controls)
        card.box.addWidget(self.dial)
        return card

    def build_calibration(self):
        self.calibration_tabs = QTabWidget()
        camera_scroll = QScrollArea()
        camera_scroll.setWidgetResizable(True)
        camera_scroll.setWidget(self.build_camera_calibration())
        self.calibration_tabs.addTab(camera_scroll, '相机内参')
        self.laser_calibration_page = LaserCalibrationPage()
        self.laser_calibration_page.completed.connect(
            lambda result: self.log('success', '光平面报告已保存 · ' + result['result_path']))
        self.laser_calibration_page.failed.connect(lambda error: self.log('error', '光平面标定失败 · ' + error))
        self.laser_calibration_page.use_in_reconstruction.connect(self.laser_to_reconstruction)
        laser_scroll = QScrollArea()
        laser_scroll.setWidgetResizable(True)
        laser_scroll.setWidget(self.laser_calibration_page)
        self.calibration_tabs.addTab(laser_scroll, '光平面')
        self.axis_calibration_page = AxisCalibrationPage()
        axis_scroll = QScrollArea()
        axis_scroll.setWidgetResizable(True)
        axis_scroll.setWidget(self.axis_calibration_page)
        self.calibration_tabs.addTab(axis_scroll, '旋转轴')
        self.calibration_workflow_page = CalibrationWorkflowPage(
            self.calibration_workflow_service, demo=self.demo,
            device_state=lambda: {'camera_connected': self.camera.connected, 'stage_connected': self.stage.connected})
        self.calibration_workflow_page.navigate_requested.connect(self.calibration_tabs.setCurrentIndex)
        self.calibration_workflow_page.busy_changed.connect(self.refresh_controls)
        self.calibration_workflow_scroll = QScrollArea()
        self.calibration_workflow_scroll.setWidgetResizable(True)
        self.calibration_workflow_scroll.setWidget(self.calibration_workflow_page)
        self.calibration_tabs.addTab(self.calibration_workflow_scroll, '自动流程')
        return self.calibration_tabs

    def build_camera_calibration(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        split = QSplitter(Qt.Horizontal)
        left = WrappingCard("标定数据集", "填写实际靶标规格。双击列表图像可查看原图并检测特征。")
        self.board_target = QComboBox()
        self.board_target.addItem('棋盘格', 'checkerboard')
        self.board_target.addItem('对称圆阵', 'symmetric_circle_grid')
        left.box.addWidget(self.board_target)
        form = QHBoxLayout()
        self.board_columns = spin(0, 30, 9 if self.demo else 0)
        self.board_rows = spin(0, 30, 6 if self.demo else 0)
        self.board_square = spin(0, 1000, 10 if self.demo else 0, 3, " mm")
        for widget in [self.board_columns, self.board_rows, self.board_square]:
            widget.setSpecialValueText("未设置")
            widget.valueChanged.connect(self.refresh_calibration_actions)
        self.board_spec_labels = []
        for caption, widget in [("内角点列", self.board_columns), ("内角点行", self.board_rows),
                                ("方格边长", self.board_square)]:
            stack = QVBoxLayout()
            label = text_label(caption, 8)
            self.board_spec_labels.append(label)
            stack.addWidget(label)
            stack.addWidget(widget)
            form.addLayout(stack)
        left.box.addLayout(form)
        toolbar = QHBoxLayout()
        self.detect_button = button("检测当前图角点", self.detect_current)
        toolbar.addWidget(self.detect_button)
        self.import_calibration_button = button("导入原始图像", self.import_images)
        self.clear_calibration_button = button("清空列表", self.clear_calibration)
        toolbar.addWidget(self.import_calibration_button)
        toolbar.addWidget(self.clear_calibration_button)
        left.box.addLayout(toolbar)
        filter_row = QHBoxLayout()
        self.calibration_search = QLineEdit(); self.calibration_search.setPlaceholderText('搜索文件、路径或相机序列号')
        self.calibration_search.textChanged.connect(self.filter_calibration_rows)
        self.calibration_role_filter = QComboBox()
        self.calibration_role_filter.addItems(('全部用途', '仅求解', '仅留出'))
        self.calibration_role_filter.currentIndexChanged.connect(self.filter_calibration_rows)
        filter_row.addWidget(self.calibration_search, 1); filter_row.addWidget(self.calibration_role_filter)
        left.box.addLayout(filter_row)
        self.board_table = table(["图像", "分辨率", "来源", "用途"])
        self.board_table.setMinimumHeight(200)
        self.board_table.setWordWrap(False); self.board_table.setTextElideMode(Qt.ElideMiddle)
        for column in (1, 2, 3):
            self.board_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.board_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.board_table.itemSelectionChanged.connect(self.refresh_calibration_actions)
        self.board_table.cellDoubleClicked.connect(self.preview_calibration_record)
        left.box.addWidget(self.board_table, 1)
        roles = QHBoxLayout()
        self.holdout_button = button("设为留出验证", self.toggle_calibration_holdout)
        self.remove_calibration_button = button("移出数据集", self.remove_selected_calibration)
        self.remove_calibration_button.setToolTip("从当前标定列表移除选中项，保留原图。")
        self.calibration_counts = text_label("求解 0 张 · 留出 0 张", 8)
        roles.addWidget(self.holdout_button)
        roles.addWidget(self.remove_calibration_button)
        roles.addWidget(self.calibration_counts, 1)
        left.box.addLayout(roles)
        history_row = QHBoxLayout()
        self.dataset_undo_button = button('撤销', self.undo_dataset)
        self.dataset_redo_button = button('重做', lambda: self.undo_dataset(redo=True))
        self.dataset_selection = QLabel('')
        self.dataset_selection.setWordWrap(True)
        history_row.addWidget(self.dataset_undo_button); history_row.addWidget(self.dataset_redo_button)
        history_row.addWidget(self.dataset_selection, 1)
        left.box.addLayout(history_row)
        self.calibrate_button = button("求解相机内参", self.run_calibration, "primary")
        self.dataset_inspection_result = None
        check_row = QHBoxLayout()
        self.dataset_check_button = button('检查标定数据集', self.inspect_calibration_dataset)
        self.dataset_check_review = button('查看检查明细', self.review_calibration_dataset)
        check_row.addWidget(self.dataset_check_button); check_row.addWidget(self.dataset_check_review)
        left.box.addLayout(check_row)
        self.dataset_check_status = QLabel('可在求解前检查整批原图、靶标检测和图像分布。')
        self.dataset_check_status.setWordWrap(True); self.dataset_check_status.setTextFormat(Qt.PlainText)
        self.dataset_check_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.box.addWidget(self.dataset_check_status)
        left.box.addWidget(self.calibrate_button)
        self.calibration_progress = TaskProgress()
        left.box.addWidget(self.calibration_progress)
        self.calibration_import_status = QLabel('')
        self.calibration_import_status.setWordWrap(True)
        self.calibration_import_status.setTextFormat(Qt.PlainText)
        self.calibration_import_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.calibration_import_status.hide()
        left.box.addWidget(self.calibration_import_status)
        self.calibration_import_rows = []
        self.import_review_button = button('查看最近导入明细', self.review_import)
        self.import_review_button.hide(); left.box.addWidget(self.import_review_button)
        self.dataset_readiness = QLabel('尚未加入标定原图。')
        self.dataset_readiness.setWordWrap(True); self.dataset_readiness.setTextFormat(Qt.PlainText)
        self.dataset_readiness.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.box.addWidget(self.dataset_readiness)
        dataset_hint = text_label("至少 8 张不同姿态的求解图像。留出图像仅用于验证。", 8)
        dataset_hint.setWordWrap(True)
        left.box.addWidget(dataset_hint)
        split.addWidget(left)
        right = WrappingCard("标定特征与拟合检查")
        self.calibration_canvas = PreviewCanvas()
        self.calibration_canvas.setMinimumHeight(260)
        right.box.addWidget(self.calibration_canvas, 1)
        self.calibration_view_controls = PreviewControls(self.calibration_canvas)
        right.box.addWidget(self.calibration_view_controls)
        self.calibration_image_status = QLabel(); self.calibration_image_status.setWordWrap(True)
        self.calibration_image_status.setTextFormat(Qt.PlainText)
        self.calibration_image_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.calibration_image_status.hide()
        review_row = QHBoxLayout(); review_row.addWidget(self.calibration_image_status, 1)
        self.cancel_calibration_review_button = button('取消读取', lambda: self.image_review.cancel())
        self.cancel_calibration_review_button.hide(); review_row.addWidget(self.cancel_calibration_review_button)
        right.box.addLayout(review_row)
        self.board_result = text_label("等待检测 · 覆盖视野的不同位置、距离与倾角", 9, "#9db4c9")
        self.board_result.setWordWrap(True)
        right.box.addWidget(self.board_result)
        self.intrinsics_task_status = QLabel('准备好数据集后可求解内参。')
        self.intrinsics_context_label = QLabel('尚无内参报告。')
        for label in (self.intrinsics_task_status, self.intrinsics_context_label):
            label.setWordWrap(True); label.setTextFormat(Qt.PlainText)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            right.box.addWidget(label)
        self.calibration_result = QPlainTextEdit()
        self.calibration_result.setReadOnly(True)
        self.calibration_result.setMaximumHeight(155)
        self.calibration_result.setPlainText("结果将在这里显示。\n重投影误差用于检查拟合，不能证明绝对三维精度。")
        right.box.addWidget(self.calibration_result)
        self.open_intrinsics_button = button("打开内参报告", self.open_intrinsics_report)
        self.open_intrinsics_button.setEnabled(False)
        self.load_intrinsics_button = button('载入内参报告', self.choose_intrinsics_report)
        self.use_intrinsics_button = button("用于光平面", self.intrinsics_to_laser)
        self.use_intrinsics_button.setEnabled(False)
        self.use_axis_intrinsics_button = button('用于旋转轴', self.intrinsics_to_axis)
        self.use_axis_intrinsics_button.setEnabled(False)
        intrinsics_actions = QHBoxLayout()
        intrinsics_actions.addStretch()
        intrinsics_actions.addWidget(self.load_intrinsics_button)
        intrinsics_actions.addWidget(self.open_intrinsics_button)
        intrinsics_actions.addWidget(self.use_intrinsics_button)
        intrinsics_actions.addWidget(self.use_axis_intrinsics_button)
        right.box.addLayout(intrinsics_actions)
        from .saved_result import SavedResultNotice
        self.saved_intrinsics = SavedResultNotice(); right.box.addWidget(self.saved_intrinsics)
        self.saved_intrinsics.retry_requested.connect(self.retry_saved_intrinsics)
        self.saved_intrinsics.recovered.connect(lambda result: self.analysis_result('recover_intrinsics', result))
        split.addWidget(right)
        split.setSizes([650, 550])
        layout.addWidget(split, 1)
        self.board_target.currentIndexChanged.connect(self.on_board_target_changed)
        return page

    def on_board_target_changed(self):
        circle = self.board_target.currentData() == 'symmetric_circle_grid'
        for label, text in zip(self.board_spec_labels,
                               ('圆心列数', '圆心行数', '圆心间距') if circle else
                               ('内角点列', '内角点行', '方格边长')):
            label.setText(text)
        self.detect_button.setText('检测当前图圆心' if circle else '检测当前图角点')
        self.board_square.setToolTip('相邻圆心的实际距离，不是圆直径。' if circle else '相邻内角点之间的实际距离。')
        self.calibration_canvas.corners = []
        self.calibration_canvas.update()
        self.board_result.setText('靶标类型已切换，请核对行列数和间距后重新检测。')
        self.refresh_calibration_actions()

    def build_sessions(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        card = Card("采集会话", "原始图像、参数与哈希保存在同一目录。演示数据单独标记。")
        row = QHBoxLayout()
        row.addWidget(button("＋  新建会话", self.new_session, "primary"))
        row.addWidget(button("刷新列表", self.refresh_sessions))
        row.addWidget(button('浏览原图', self.review_selected_session))
        row.addWidget(button("打开选中目录", self.open_selected_session))
        row.addWidget(button("载入到标定", self.session_to_calibration))
        row.addWidget(button("载入到重建", self.session_to_reconstruction))
        row.addStretch()
        card.box.addLayout(row)
        self.session_table = table(["会话", "创建时间 UTC", "图像", "来源"])
        self.session_table.setColumnCount(5)
        self.session_table.setHorizontalHeaderLabels(['会话', '创建时间 UTC', '图像', '来源', '状态'])
        self.session_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.session_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.session_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.session_table.horizontalHeader().setSortIndicator(1, Qt.DescendingOrder)
        filters = QHBoxLayout()
        self.session_search = QLineEdit()
        self.session_search.setPlaceholderText('搜索会话、标题、日期或目录')
        self.session_search.setClearButtonEnabled(True)
        self.session_source = QComboBox()
        for label, value in (('全部来源', ''), ('硬件', 'hardware'), ('演示', 'demo'), ('未知来源', 'unknown')):
            self.session_source.addItem(label, value)
        filters.addWidget(self.session_search, 1)
        filters.addWidget(self.session_source)
        self.session_audit_button = button('检查会话文件', self.audit_selected_session)
        filters.addWidget(self.session_audit_button)
        card.box.addLayout(filters)
        card.box.addWidget(self.session_table, 1)
        self.session_catalog_status = QLabel('采集记录尚未刷新。')
        self.session_catalog_status.setWordWrap(True)
        self.session_catalog_status.setTextFormat(Qt.PlainText)
        card.box.addWidget(self.session_catalog_status)
        self.session_directory = QLineEdit()
        self.session_directory.setReadOnly(True)
        self.session_directory.setPlaceholderText('选中会话的目录')
        self.session_directory.setAccessibleName('选中会话目录')
        card.box.addWidget(self.session_directory)
        self.session_detail = QLabel('选择会话可查看目录与记录状态。')
        self.session_detail.setWordWrap(True)
        self.session_detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.session_detail.setTextFormat(Qt.PlainText)
        self.session_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        card.box.addWidget(self.session_detail)
        self.session_items = []
        self.session_catalog = SessionCatalogController(self)
        self.session_search.textChanged.connect(lambda: self.session_catalog.render())
        self.session_source.currentIndexChanged.connect(lambda: self.session_catalog.render())
        self.session_table.itemSelectionChanged.connect(self.show_session_detail)
        self.session_table.cellDoubleClicked.connect(lambda *_: self.review_selected_session())
        layout.addWidget(card, 1)
        return page

    def build_diagnostics(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        row = QHBoxLayout()
        settings = WrappingCard("本地配置", "相机SDK与工作目录")
        settings_path = ROOT / "configs" / "workbench.json"
        try:
            preferences = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            preferences = {}
        self.sdk_path = QLineEdit(preferences.get("sdk_path", r"D:\download\海康\MVS\Development\Samples\Python\MvImport"))
        self.sdk_path.editingFinished.connect(self.save_preferences)
        settings.box.addWidget(text_label("MVS Python模块目录", 9))
        settings.box.addWidget(self.sdk_path)
        sdk_hint = text_label("更换SDK目录后重新启动工作台。相机连接前请释放MVS中的设备占用。", 8)
        sdk_hint.setWordWrap(True); sdk_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        settings.box.addWidget(sdk_hint)
        settings.box.addWidget(text_label("采集目录", 9))
        output = QLineEdit(str(self.sessions.root))
        output.setReadOnly(True)
        settings.box.addWidget(output)
        settings.box.addWidget(text_label('软件版本 · ' + APP_VERSION, 9))
        settings.box.addWidget(button('打开数据目录', lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT)))))
        self.data_directory_button = button('选择其他数据目录…', self.choose_data_directory)
        settings.box.addWidget(self.data_directory_button)
        mode_button = button("启动硬件窗口" if self.demo else "打开界面演示", self.open_other_mode)
        settings.box.addWidget(mode_button)
        row.addWidget(settings, 1)
        diagnostics = WrappingCard("设备诊断", "导出的状态不包含图像像素，可用于复现通信与采集问题。")
        actions = QHBoxLayout()
        actions.addWidget(button("刷新状态", self.refresh_diagnostic_text))
        actions.addWidget(button("复制状态", self.copy_diagnostics))
        self.diagnostic_export_button = button("导出诊断…", self.export_diagnostics, "primary")
        actions.addWidget(self.diagnostic_export_button)
        diagnostics.box.addLayout(actions)
        self.diagnostic_text = QPlainTextEdit()
        self.diagnostic_text.setReadOnly(True)
        self.diagnostic_text.setMinimumHeight(170)
        diagnostics.box.addWidget(self.diagnostic_text)
        self.diagnostic_export_status = QLabel('导出包含版本、设备状态与最近事件。保留路径、设备序列号和最近相机搜索的网络地址。')
        self.diagnostic_export_status.setWordWrap(True); self.diagnostic_export_status.setTextFormat(Qt.PlainText)
        self.diagnostic_export_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        diagnostics.box.addWidget(self.diagnostic_export_status)
        self.diagnostic_export_path = QLineEdit(); self.diagnostic_export_path.setReadOnly(True)
        self.diagnostic_export_path.hide(); diagnostics.box.addWidget(self.diagnostic_export_path)
        self.runtime_error_button = QPushButton('查看程序错误（0）')
        self.runtime_error_button.setEnabled(False)
        diagnostics.box.addWidget(self.runtime_error_button)
        row.addWidget(diagnostics, 2)
        layout.addLayout(row, 1)
        log = WrappingCard("当前窗口事件记录", '最多保留最近 1,000 条；关闭窗口后需使用已导出的诊断查看。')
        filters = QHBoxLayout()
        self.log_search = QLineEdit(); self.log_search.setPlaceholderText('搜索时间或事件内容')
        self.log_search.setClearButtonEnabled(True)
        self.log_level = QComboBox(); self.log_level.addItem('全部级别', '')
        from .diagnostics import LEVEL_NAMES
        for key, label in LEVEL_NAMES.items(): self.log_level.addItem(label, key)
        self.log_pause = QCheckBox('暂停显示')
        self.log_copy_button = button('复制筛选记录', self.copy_log_view)
        filters.addWidget(self.log_search, 1); filters.addWidget(self.log_level)
        filters.addWidget(self.log_pause); filters.addWidget(self.log_copy_button)
        log.box.addLayout(filters)
        self.log_summary = QLabel(); self.log_summary.setWordWrap(True)
        self.log_summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        log.box.addWidget(self.log_summary)
        self.full_log = QPlainTextEdit()
        self.full_log.setReadOnly(True)
        self.full_log.setMinimumHeight(160)
        log.box.addWidget(self.full_log)
        self.log_refresh_timer = QTimer(self); self.log_refresh_timer.setSingleShot(True)
        self.log_refresh_timer.timeout.connect(self.refresh_log_view)
        self.log_search.textChanged.connect(self.refresh_log_view)
        self.log_level.currentIndexChanged.connect(self.refresh_log_view)
        self.log_pause.toggled.connect(self.pause_log_view)
        layout.addWidget(log, 1)
        self.diagnostic_page_scroll = QScrollArea()
        self.diagnostic_page_scroll.setWidgetResizable(True)
        self.diagnostic_page_scroll.setWidget(page)
        return self.diagnostic_page_scroll

    def update_clock(self):
        self.clock_label.setText(datetime.now().strftime("%Y.%m.%d   %H:%M:%S") + "  ·  LOCAL")

    def save_preferences(self):
        path = ROOT / "configs" / "workbench.json"
        try:
            save_preferences(path, dict(sdk_path=self.sdk_path.text(), theme=self.theme_name))
        except (OSError, ValueError) as exc:
            self.log('error', '设置未保存：' + str(exc))

    def set_theme(self, name, persist=True):
        self.theme_name = name
        apply_theme(self, name)
        self.theme_buttons.button(0 if name == "light" else 1).setChecked(True)
        for index in range(len(self.PAGE_NAMES)):
            item = self.nav.button(index)
            item.setIcon(nav_icon(index, self.theme_colors["accent"] if item.isChecked() else self.theme_colors["secondary"]))
        if persist:
            self.save_preferences()

    def switch_page(self, index):
        self.pages.setCurrentIndex(index)
        self.capture_button.setVisible(index != 7)
        self.nav.button(index).setChecked(True)
        subtitles = ["调整视野，观察信号，留住每一次采集。", "先建立可靠的相机几何，再进入光平面与旋转轴标定。",
                     "每张原图都有来源，每次实验都可追溯。", "让设备状态、参数与问题记录保持透明。",
                     "通过 RS-485 调试 YX-P100S，观察位置、速度和转矩。",
                     "使用单激光原图、相机内参和实测位姿离线生成点云。",
                     "逐站采集，停稳后拍照，支持续采。",
                     "双机预览、静止图对采集、双目标定与点云重建。"]
        self.page_title.setText(self.PAGE_NAMES[index])
        self.page_subtitle.setText(subtitles[index])
        for i in range(len(self.PAGE_NAMES)):
            self.nav.button(i).setIcon(nav_icon(i, self.theme_colors["accent"] if i == index else self.theme_colors["secondary"]))
        if index == 2: self.refresh_sessions()
        if index == 3: self.refresh_diagnostic_text()

    def start_demo(self):
        self.on_cameras([{"serial": "DEMO-MONO-001", "model": "模拟黑白相机"}])
        self.on_ports([{"port": "DEMO", "description": "模拟转台"}])
        self.camera.submit("connect", serial="DEMO-MONO-001", exposure=2000, gain=0)
        self.stage.submit("connect", port="DEMO")

    def enumerate_cameras(self):
        if not self.camera_search_button.isEnabled():
            return
        self.camera_search_pending = True
        self.camera_discovery_button.setEnabled(False)
        self.camera_discovery_label.setText('正在搜索相机…')
        self.camera_discovery_label.show()
        self.camera_settings.refresh()
        self.camera.submit("enumerate", sdk_path=self.sdk_path.text())

    def on_camera_discovery(self, result):
        self.camera_search_pending = False
        self.last_camera_discovery = result
        error = result['error']
        if error:
            self.on_cameras([])
            detail = '搜索失败：' + error
        else:
            items = result['devices']
            self.on_cameras(items)
            detail = (f'找到 {len(items)} 台相机。' if items else
                      '未发现相机。检查相机供电、网口指示灯和网线，或检查 USB 连接，再点击搜索。')
            self.log('info' if items else 'warning', detail)
        self.camera_discovery_label.setText(detail)
        self.camera_discovery_label.show()
        self.camera_discovery_button.setEnabled(True)
        self.camera_discovery_button.show()
        self.camera_settings.refresh()
        if self.pages.currentIndex() == 3:
            self.refresh_diagnostic_text()

    def show_camera_discovery(self):
        if self.last_camera_discovery is None or self.camera_search_pending:
            return
        from .camera_discovery import discovery_text
        dialog = QDialog(self)
        dialog.setWindowTitle('相机搜索详情')
        dialog.resize(670, 430)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(discovery_text(self.last_camera_discovery))
        text.setReadOnly(True)
        text.setAccessibleName('相机搜索结果和本机网卡状态')
        layout.addWidget(text)
        actions = QHBoxLayout()
        actions.addWidget(button('复制详情', lambda: QApplication.clipboard().setText(text.toPlainText())))
        actions.addStretch()
        actions.addWidget(button('关闭', dialog.accept))
        layout.addLayout(actions)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def on_cameras(self, items):
        previous = self.camera_combo.currentData()
        self.camera_combo.clear()
        for item in items:
            self.camera_combo.addItem(f"{item['model']}  ·  {item['serial']}", item["serial"])
        if not items: self.camera_combo.addItem("未发现相机", "")
        index = self.camera_combo.findData(previous)
        if index >= 0: self.camera_combo.setCurrentIndex(index)

    def on_ports(self, items):
        previous = self.port_combo.currentData()
        self.port_combo.clear()
        for item in items:
            self.port_combo.addItem(f"{item['port']} · {item['description']}", item["port"])
        if not items: self.port_combo.addItem("未发现串口", "")
        else:
            preferred = next((i for i, item in enumerate(items) if item["port"] == previous), None)
            if preferred is None:
                preferred = next((i for i, item in enumerate(items) if "CH340" in item["description"].upper()), 0)
            self.port_combo.setCurrentIndex(preferred)

    def connect_camera(self):
        if not self.camera_connect_button.isEnabled():
            return
        if self.camera_state.get("connected"):
            self.camera.submit("disconnect")
        else:
            serial = self.camera_combo.currentData()
            if not serial:
                self.log("error", "请先搜索并选择相机")
                return
            self.camera_settings.request("connect", serial=serial, sdk_path=self.sdk_path.text())

    def connect_stage(self):
        if self.stage_state.get("connected"):
            self.stage.submit("disconnect")
        else:
            port = self.port_combo.currentData()
            if not port:
                self.log("error", "请先选择USB转485串口")
                return
            self.stage.submit("connect", port=port)

    def toggle_live(self):
        if self.image_review.active:
            self.image_review.resume()
            self.camera.submit('live', enabled=True)
            return
        self.camera.submit("live", enabled=not self.camera_state.get("live", False))

    def apply_camera_parameters(self):
        if self.camera_parameters_button.isEnabled():
            self.camera_settings.request("parameters")

    def capture(self):
        self.capture_control.request()

    def open_camera_capture_check(self):
        if not self.camera_capture_check_button.isEnabled():
            return
        from .camera_capture_check_dialog import CameraCaptureCheckDialog
        if self.capture_check_dialog is None:
            self.capture_check_dialog = CameraCaptureCheckDialog(self)
        self.capture_check_dialog.refresh()
        self.capture_check_dialog.open()

    def new_session(self):
        self.camera.submit('new_session')

    def on_session_created(self, header):
        self.footer_session.setText("当前会话  " + header["session_id"])
        self.stat_captures.value.setText("0")
        self.log("info", "新会话已创建：" + header["session_id"])
        self.refresh_sessions()

    def on_frame(self, gray, metadata):
        self.latest_camera_metadata = dict(metadata)
        if self.image_review.active:
            self.refresh_controls()
            return
        if self.image_review.resume_after_ns is not None:
            stamp = metadata.get('trigger_perf_counter_ns')
            if type(stamp) is not int or stamp < self.image_review.resume_after_ns:
                self.refresh_controls()
                return
            self.image_review.resume_after_ns = None
        self.viewing_record = False
        self.current_gray, self.current_metadata = gray, metadata
        self.canvas.corners = []
        self.canvas.set_frame(gray)
        if self.analysis is None:
            self.calibration_canvas.set_frame(gray)
        now = time.monotonic()
        self.frame_times = [v for v in self.frame_times if now - v < 2] + [now]
        fps = (len(self.frame_times) - 1) / max(0.001, now - self.frame_times[0])
        self.frame_label.setText(f"MONO8 · {metadata['width']} × {metadata['height']} · {fps:.1f} fps · 帧 {metadata['frame_number']}")
        self.frame_label.setToolTip(self.frame_label.text())
        if self.camera_state.get("live"):
            self.live_label.setText("●  演示预览" if self.demo else "●  实时预览")
        self.stat_frame.value.setText(f"{metadata['width']}×{metadata['height']}")
        label_style(self.stat_frame.value, "color:#f1f7ff; font-size:19pt; font-weight:600;")
        self.stat_frame.detail.setText("模拟图像 · 演示" if self.demo else "原始Mono8 · 无显示叠加")
        self.show_image_statistics(metadata['statistics'])
        self.refresh_controls()

    def show_image_statistics(self, statistics, *, historical=False):
        self.stat_brightness.value.setText(f"{statistics['mean']:.1f}")
        self.stat_brightness.detail.setText(('历史图 · ' if historical else '') + ('ROI区域统计' if self.canvas.roi else '全图统计 · 8 bit'))
        self.stat_saturation.value.setText(f"{statistics['saturated_pct']:.2f}")
        self.histogram.set_values(statistics["histogram"])

    def on_camera_state(self, state):
        self.camera_state.update(state)
        connected = state.get("connected", False)
        error = state.get("error")
        if connected:
            self.camera_discovery_label.hide()
        self.camera_badge.setText("相机 · " + ("演示" if self.demo and connected else
                                               "已连接" if connected else "异常" if error else "未连接"))
        if state.get("stereo_serials"):
            self.camera_badge.setText("双目 · 演示" if self.demo else "双目 · 已连接")
        self.camera_connect_button.setText("断开相机" if connected else "连接相机")
        self.live_button.setText('返回相机预览' if self.image_review.active else "暂停预览" if state.get("live") else "开始预览")
        if not state.get("live") and not self.image_review.active:
            self.live_label.setText("○  预览暂停" if connected else "○  相机异常" if error else "○  待连接")
        if not connected or not state.get('frame_available', True): self.latest_camera_metadata = {}
        if ((not connected or not state.get("frame_available", True)) and self.current_gray is not None
                and not self.image_review.active
                and not self.viewing_record and "frame_id" not in self.current_metadata):
            self.current_gray, self.current_metadata = None, {}
            self.frame_times = []
            self.canvas.clear_frame()
            self.calibration_canvas.clear_frame()
            self.frame_label.setText("等待相机帧")
            self.roi_label.setText("ROI 未设置")
            self.stat_frame.value.setText("—")
            self.stat_brightness.value.setText("—")
            self.stat_saturation.value.setText("—")
            self.histogram.set_values([0] * 256)
        self.camera_settings.on_state(self.camera_state)
        self.refresh_controls()
        if self.pages.currentIndex() == 3:
            self.refresh_diagnostic_text()

    def on_stage_state(self, state):
        self.stage_state.update(state)
        state = self.stage_state
        self.refresh_controls()
        connected = state.get("connected", False)
        feedback_available = connected and not state.get('error') and state.get('feedback_valid') is not False
        alarm = state.get("alarm") if feedback_available else None
        self.stage_badge.setText("转台 · " + ("异常" if state.get("error") or alarm else
                                 "演示" if self.demo and connected else "已连接" if connected else "未连接"))
        self.stage_connect_button.setText("断开转台" if connected else "连接转台")
        speed = state.get("speed_rpm") if feedback_available else None
        self.stage_speed_label.setText(f"电机  {speed if speed is not None else '—'} rpm")
        self.stage_alarm_label.setText("无报警" if alarm == 0 else "Err 1 · 超速" if alarm == 1 else
                                       "报警  " + str(alarm) if alarm is not None else "报警状态未知")
        self.dial.angle = state.get("angle_deg")
        self.dial.update()
        if state.get("operation_status") == "stop_unverified_use_physical_emergency_stop" and not state.get("busy"):
            self.stage_note.setText("停止状态未确认，请使用物理急停。")
        elif state.get("operation_status") == "restore_failed_motor_disable_verified" and not state.get("busy"):
            self.stage_note.setText("已撤能，面板配置恢复待确认。")
        elif state.get("operation_status") == "control_mode_configuration_unverified" and not state.get("busy"):
            self.stage_note.setText("模式切换结果未确认，请核对驱动器面板和诊断记录。")
        elif state.get("error"):
            self.stage_note.setText(stage_connection_text(state))
        elif alarm:
            self.stage_note.setText("驱动器报警，请检查面板。")
        elif state.get("busy"):
            phases = {"checking": "核对启动条件", "qualifying": "零速使能检查",
                      "moving": "正在点动", "stopping": "正在核验停稳",
                      "switching": "正在切换并核对驱动器模式",
                      "restarting": "驱动器重启中，等待读回模式"}
            self.stage_note.setText(phases.get(state.get("phase"), "正在执行控制任务") + " · 可请求停止")
        elif connected and state.get("read_only"):
            self.stage_note.setText("切换模式、点动和零速检查需要控制连接。")
        elif connected and state.get("software_enable") is None:
            self.stage_note.setText("使能状态待刷新。")
        elif state.get("operation_failed"):
            self.stage_note.setText("最近操作未通过，详情见诊断记录。")
        elif self.stage_controls.active_mode() == 0:
            self.stage_note.setText("位置给定待实机验收，切回速度模式可点动。")
        elif self.demo and connected:
            self.stage_note.setText("演示状态 · 角度与运动为模拟。")
        elif self.stage_controls.ready():
            self.stage_note.setText("已撤能，可执行单次点动。")
        elif connected:
            self.stage_note.setText(state.get("verified_trial_reason") or "等待停稳和使能状态。")
        else:
            self.stage_note.setText("连接后读取真实状态；输出角度暂未标定。")
        if self.pages.currentIndex() == 3:
            self.refresh_diagnostic_text()

    def refresh_controls(self):
        camera = self.camera_state.get("connected", False)
        scanning = self.scan_page.worker is not None
        self.scan_page.set_camera_state(self.camera_state, self.latest_camera_metadata, stage_state=self.stage_state)
        self.live_button.setText('返回相机预览' if self.image_review.active else '暂停预览' if self.camera_state.get('live') else '开始预览')
        capture_pending = hasattr(self, 'capture_control') and self.capture_control.pending is not None
        checking_camera = self.camera_capture_check_running()
        self.capture_button.setEnabled(camera and not self.closing and not scanning and not capture_pending and not checking_camera)
        self.camera_capture_check_button.setEnabled(not self.closing and not scanning and not capture_pending)
        if getattr(self, 'capture_check_dialog', None) is not None:
            self.capture_check_dialog.refresh()
        self.capture_button.setText('采集处理中…' if capture_pending else '＋  采集原图')
        capture_outcome = self.capture_control.last_outcome if hasattr(self, 'capture_control') else None
        self.capture_audit_button.setVisible(bool(capture_outcome and capture_outcome.get('session_directory')))
        self.capture_audit_button.setEnabled(not capture_pending and not self.closing)
        self.live_button.setEnabled(camera and not self.closing and not scanning and not checking_camera)
        self.camera_connect_button.setEnabled(not self.closing and not scanning)
        self.camera_parameters_button.setEnabled(camera and not self.closing and not scanning)
        connected = self.stage_state.get("connected", False)
        busy = self.stage_state.get("busy", False)
        control_connected = connected and not self.stage_state.get("read_only", False)
        self.stage_prepare_button.setEnabled(connected and not busy and not self.closing)
        self.stage_controls.set_state(self.stage_state, closing=self.closing)
        self.global_stop.setEnabled(control_connected or scanning or self.calibration_workflow_page.hardware_running())
        self.stage_connect_button.setEnabled(not busy and not self.closing)
        self.data_directory_button.setEnabled(not self.closing and not busy and not scanning and not capture_pending and not checking_camera)
        analyzing = self.analysis is not None
        self.detect_button.setEnabled(self.current_gray is not None and not analyzing and self.image_review.worker is None)
        for control in (self.cancel_image_review_button, self.cancel_calibration_review_button):
            control.setVisible(self.image_review.worker is not None and self.image_review.active)
            control.setEnabled(not self.image_review.cancelling and not self.closing)
        self.refresh_calibration_actions()
        if hasattr(self, 'camera_settings'):
            self.camera_settings.refresh()

    def camera_capture_check_running(self):
        dialog = getattr(self, 'capture_check_dialog', None)
        return dialog is not None and dialog.pending is not None

    def stop_stage(self):
        self.scan_page.progress.request_cancel()
        self.calibration_workflow_page.request_cancel()
        self.stage.request_stop()
        self.log("warning", "已请求软件停止；通信失联时请使用物理急停")

    def use_scan_manifest(self, path):
        job = self.scan_page.job
        if job is None or not getattr(job, 'verified_manifest_sha256', None):
            self.log('warning', '扫描清单尚未核对，请返回扫描任务重新点击“转到重建”。')
            return
        if not self.reconstruction_page.set_scan_manifest(path, job.verified_manifest_sha256):
            self.log('warning', '重建任务正在运行，请完成或取消后再切换输入。')
            return
        self.switch_page(self.RECONSTRUCTION_INDEX)
        self.log('info', '扫描原图已载入重建输入。选择匹配的内参与光平面后，打开转台扫描几何以使用已核对的角度。')

    def on_stage_completed(self, result):
        self.last_stage_result = result
        self.refresh_diagnostic_text()

    def toggle_overlay(self, name, checked):
        setattr(self.canvas, name, checked)
        if name == "roi_mode": self.canvas.setCursor(Qt.CrossCursor if checked else Qt.ArrowCursor)
        self.canvas.update()

    def on_roi(self, roi):
        self.roi_label.setText(f"ROI {roi[2]} × {roi[3]} @ {roi[0]}, {roi[1]}" if roi else "ROI 未设置")
        if hasattr(self, 'image_review') and self.image_review.active:
            if not self.image_review.applying and self.viewing_record and self.current_gray is not None:
                from .core import image_statistics
                self.show_image_statistics(image_statistics(self.current_gray, roi), historical=True)
            return
        self.camera.submit("roi", roi=roi)

    def on_saved(self, record):
        self.stat_captures.value.setText(str(record.get('session_frame_count', self.sessions.count)))
        self.footer_session.setText("当前会话  " + record["session_id"])
        self.thumbnail_empty.hide()
        item = button(Path(record["image_path"]).stem[:8] + "\n" + record["saved_utc"][11:19],
                      lambda checked=False, r=record: self.view_record(r))
        item.setToolTip(record["image_path"])
        item.setFixedWidth(110)
        self.thumbnail_box.insertWidget(self.thumbnail_box.count() - 1, item)
        while self.thumbnail_box.count() > 7:
            old = self.thumbnail_box.takeAt(1)
            if old.widget(): old.widget().deleteLater()
        if record.get('capture_intent', {}).get('add_to_calibration') is True:
            self.change_dataset([*self.calibration_records, record], self.calibration_holdout, '加入采集图')
        self.refresh_sessions()

    def view_record(self, record):
        self.image_review.request(record)

    def preview_calibration_record(self, row, column=0):
        if self.analysis is None and 0 <= row < len(self.calibration_records):
            self.view_record(self.calibration_records[row])

    def detect_current(self):
        if self.current_gray is None: return
        if self.board_columns.value() < 3 or self.board_rows.value() < 3:
            self.log("error", "请先填写实际标定特征的行列数")
            return
        if self.camera_state.get("connected"):
            self.camera.submit("live", enabled=False)
        self.analysis_image = self.current_gray.copy()
        self.analysis_frame_from_camera = not self.viewing_record and "frame_id" not in self.current_metadata
        self.start_analysis("detect", (self.analysis_image, int(self.board_columns.value()), int(self.board_rows.value()),
                                       self.board_target.currentData()))

    def start_analysis(self, action, data):
        if self.analysis is not None: return
        worker = AnalysisWorker(action, data)
        self.analysis = worker
        self.calibration_progress.start(worker.cancel_event)
        worker.progress.connect(self.calibration_progress.update_progress)
        worker.cancelled.connect(lambda: self.analysis_cancelled(action))
        worker.result.connect(lambda result, kind=action: self.analysis_result(kind, result))
        worker.error.connect(lambda error, kind=action: self.analysis_error(kind, error))
        worker.saved_unverified.connect(self.show_saved_intrinsics)
        worker.finished.connect(self.analysis_finished)
        self.refresh_controls()
        self.log("info", {'detect': '正在检测标定特征…', 'import': '正在读取原图与采集元数据…',
                          'dataset_inspect': '正在检查整批标定原图与靶标，未求解内参…',
                          'session_import': '正在后台核对所选会话原图与采集身份…',
                          'calibrate': '正在求解内参，请稍候…'}[action])
        if action in ('import', 'session_import'):
            self.calibration_import_rows = []
            self.import_review_button.hide()
            self.calibration_import_status.setText('正在核对原图与采集身份，完成前保留现有数据集。')
            self.calibration_import_status.show()
        if action == "calibrate":
            self.intrinsics_task_status.setText('正在求解相机内参并检查留出图像…'
                + (' 下方仍为上一份报告。' if self.last_calibration else ''))
            self.open_intrinsics_button.setEnabled(False)
            self.use_intrinsics_button.setEnabled(False)
        worker.start()

    def show_saved_intrinsics(self, result, reason):
        self.saved_intrinsics.offer(result, reason)
        self.intrinsics_task_status.setText('报告已写出但尚未核对，当前已确认结果保持不变。')
        self.log('warning', '内参报告待核对：' + result['result_path'] + '；' + reason)

    def retry_saved_intrinsics(self):
        if self.analysis is not None or self.closing or not self.saved_intrinsics.pending: return
        worker = self.saved_intrinsics.make_worker('intrinsics', self.calibration_progress)
        self.analysis = worker; worker.finished.connect(self.analysis_finished)
        self.intrinsics_task_status.setText('正在核对已写出的内参报告，不重新求解。')
        self.refresh_controls(); worker.start()

    def analysis_finished(self):
        worker = self.analysis
        self.analysis = None
        self.calibration_progress.finish()
        if worker: worker.deleteLater()
        self.refresh_controls()

    def analysis_cancelled(self, action):
        if action == 'dataset_inspect':
            self.dataset_check_status.setText('数据集检查已取消，保留上次检查记录。')
            self.log('info', '数据集检查已取消；原图、分组与内参未改变。')
            return
        if action in ('import', 'session_import'):
            self.calibration_import_status.setText('导入已取消，原有数据集保持不变。')
            self.log('info', '图像导入已取消，原有数据集保持不变。')
            return
        message = '内参求解已取消，可调整数据集后重新开始。' if action == 'calibrate' else '标定特征检测已取消。'
        if action == 'calibrate':
            self.intrinsics_task_status.setText(message + (' 已保留上一份报告。' if self.last_calibration else ''))
        else:
            self.board_result.setText(message)
        self.log('info', message)

    def analysis_error(self, action, error):
        if action == 'dataset_inspect':
            self.dataset_check_status.setText('数据集检查失败：' + error + '；保留上次记录。')
        if action in ('import', 'session_import'):
            self.calibration_import_status.setText('导入失败，原有数据集保持不变：' + error)
        if action == "calibrate":
            self.intrinsics_task_status.setText('本次求解失败：' + error
                + ('；已保留上一份报告。' if self.last_calibration else ''))
        self.log("error", error)

    def analysis_result(self, action, result):
        if action == 'dataset_inspect':
            if self.closing or (self.analysis is not None and self.analysis.cancel_event.is_set()):
                self.analysis_cancelled(action)
                return
            self.dataset_inspection_result = result
            fit, held = result['groups']['fit'], result['groups']['holdout']
            missing = result['view_comparison']['minimum_fit_views'] - fit['usable_views']
            weak = result.get('planar_constraints', {}).get('status') == 'weak'
            self.dataset_check_status.setText(f"检查完成：求解检出 {fit['detected_unique']} 张，计入 {fit['usable_views']} 个视图。"
                f"留出计入 {held['usable_views']} 个视图。"
                + (f'求解至少还需 {missing} 个可计入的视图。' if missing > 0 else '')
                + (' 求解组平面约束偏弱，请补充不同倾角。' if weak else ''))
            self.log('info', self.dataset_check_status.text())
            return
        if action == 'session_import':
            from .dataset_history import snapshot
            if result['rejected']:
                self.set_import_review(result, withheld_reason='本批次有原图未通过，会话导入整批未提交')
                self.calibration_import_status.setText(f"{len(result['rejected'])} 张原图未通过核对，数据集保持不变。"
                    + ' 首项原因：' + result['rejected'][0]['reason'] + '；可查看本次导入明细。')
                for failure in result['rejected']:
                    self.log('warning', '未导入 ' + failure['path'] + '：' + failure['reason'])
                self.log('error', f"{len(result['rejected'])} 张原图未通过核对，数据集保持不变。请修复或重新选择。")
                return
            if result['mode'] == 'replace':
                if snapshot(self.calibration_records, self.calibration_holdout)[0] != result['expected_dataset']:
                    self.set_import_review(result, withheld_reason='核对期间数据集已变化，替换未提交')
                    self.calibration_import_status.setText('核对期间数据集发生变化，未替换。请重新选择会话原图。')
                    self.log('warning', '核对期间数据集发生变化，未替换。请重新选择会话原图。')
                    return
                if not result['records']:
                    self.log('warning', '没有可载入的原图，数据集保持不变。'); return
                holdout = self.calibration_holdout & {record['image_sha256'] for record in result['records']}
                self.change_dataset(result['records'], holdout, '替换为所选会话原图')
                self.set_import_review(result)
                self.calibration_import_status.setText(f"会话载入完成：{len(result['records'])} 张原图 · "
                    f"重复 {result['duplicates']} 张。可撤销恢复原数据集。")
                self.log('info', f"已载入 {len(result['records'])} 张会话原图；可撤销恢复原数据集。")
                return
            action = 'import'
        if action == 'import':
            known = {record['image_sha256'] for record in self.calibration_records}
            added = [record for record in result['records'] if record['image_sha256'] not in known]
            self.change_dataset([*self.calibration_records, *added], self.calibration_holdout, '导入图像')
            duplicates = result['duplicates'] + len(result['records']) - len(added)
            self.set_import_review(result, added_hashes={record['image_sha256'] for record in added})
            for failure in result['rejected']:
                self.log('warning', '未导入 ' + failure['path'] + '：' + failure['reason'])
            self.log('warning' if result['rejected'] else 'info',
                     f"已导入 {len(added)} 张 · 重复 {duplicates} 张 · 未通过 {len(result['rejected'])} 张")
            self.calibration_import_status.setText(f"导入完成：新增 {len(added)} 张 · 重复 {duplicates} 张 · "
                f"未通过 {len(result['rejected'])} 张；可查看本次导入明细。")
        elif action == "detect":
            if self.analysis_frame_from_camera and not self.camera_state.get("connected"):
                return
            self.calibration_canvas.set_frame(self.analysis_image)
            self.calibration_canvas.corners = result["corners"]
            self.calibration_canvas.update()
            if result["found"]:
                feature = '圆心' if result.get('target_type') == 'symmetric_circle_grid' else '角点'
                self.board_result.setText(f"完整{feature} {len(result['corners'])} 个 · 靶标覆盖 {result['coverage_pct']:.1f}%")
                self.log("success", self.board_result.text())
            else:
                self.board_result.setText("未检出完整靶标：检查类型、行列数、对焦、曝光与激光覆盖。")
                self.log("warning", self.board_result.text())
        else:
            self.saved_intrinsics.clear_matching(result)
            self.last_calibration = result
            self.intrinsics_file_problem = False
            self.intrinsics_task_status.setText('已重新核对内参报告，未重新求解。' if action == 'recover_intrinsics' else '本次内参求解完成。')
            matrix = result["camera_matrix"]
            holdout = result["holdout"]
            validation = f"留出验证  {holdout['evaluated']} / {holdout['selected']} 张"
            if holdout["rms_reprojection_px"] is not None:
                validation += f" · RMS {holdout['rms_reprojection_px']:.4f} px"
            self.calibration_result.setPlainText(
                ('演示内参 · ' if result.get('source') == 'demo' else '')
                + f"求解图像  {len(result['used_images'])} 张 · RMS {result['rms_reprojection_px']:.4f} px\n"
                f"{validation}\n"
                f"fx / fy  {matrix[0][0]:.2f} / {matrix[1][1]:.2f} px\n"
                f"cx / cy  {matrix[0][2]:.2f} / {matrix[1][2]:.2f} px\n"
                "误差单位为像素。三维尺寸精度需用独立量具核验。\n" + result["result_path"])
            self.open_intrinsics_button.setEnabled(True)
            self.use_intrinsics_button.setEnabled(True)
            self.refresh_intrinsics_context(force=True)
            self.log("success", "内参结果已保存：" + result["result_path"])

    def open_intrinsics_report(self):
        path = self.last_calibration["result_path"]
        self.show_intrinsics_report(path)

    def choose_intrinsics_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, '载入相机内参报告', str(ROOT / 'results'), '内参报告 (*.json)')
        if filename:
            self.show_intrinsics_report(filename, use_as_current=True)

    def show_intrinsics_report(self, path, *, use_as_current=False):
        from .intrinsics_review import load_intrinsics_review
        from .intrinsics_review_dialog import IntrinsicsReviewDialog
        if self.analysis is not None:
            self.log('warning', '请等待当前标定任务结束后查看报告。')
            return
        try:
            review = load_intrinsics_review(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.log('error', '内参报告未载入：' + str(exc))
            return
        if use_as_current:
            self.last_calibration = {**review['report'], 'result_path': review['report_path'],
                                     'viewer_report_sha256': review['report_sha256']}
            self.intrinsics_file_problem = False
            self.intrinsics_task_status.setText('已载入已有报告，未重新求解。')
            self.calibration_result.setPlainText('已载入已有内参报告；未重新求解。\n'
                                                + '来源：' + {'demo': '演示合成', 'hardware': '硬件采集', 'import': '外部图像'}.get(review['report'].get('source'), '未记录') + '\n'
                                                + f"相机：{review['report'].get('serial') or '未记录'}\n"
                                                + review['report_path'])
            self.open_intrinsics_button.setEnabled(True)
            self.use_intrinsics_button.setEnabled(True)
            self.refresh_intrinsics_context(force=True)
        IntrinsicsReviewDialog(review, self).exec_()

    def intrinsics_to_laser(self):
        self.handoff_intrinsics(self.laser_calibration_page, 1, '光平面')

    def intrinsics_to_axis(self):
        self.handoff_intrinsics(self.axis_calibration_page, 2, '旋转轴')

    def handoff_intrinsics(self, page, tab, label):
        if self.analysis is not None or not self.last_calibration or self.intrinsics_file_problem:
            return
        from .intrinsics_review import load_intrinsics_review
        try:
            review = load_intrinsics_review(self.last_calibration['result_path'])
            expected = self.last_calibration.get('viewer_report_sha256')
            if expected:
                unchanged = expected == review['report_sha256']
            else:
                unchanged = review['report'] == {key: value for key, value in self.last_calibration.items()
                    if key != 'result_path' and not key.startswith('viewer_')}
            if not unchanged: raise ValueError('报告文件已改变，请重新载入后再使用')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.intrinsics_file_problem = True
            self.intrinsics_task_status.setText(f'报告未传入{label}：' + str(exc))
            self.refresh_intrinsics_context(force=True)
            return
        self.refresh_intrinsics_context(force=True)
        if self.intrinsics_context_state != 'matching':
            self.log('info', '本次使用已有内参报告；它不是当前输入的新求解结果。')
        if page.set_intrinsics(review):
            self.calibration_tabs.setCurrentIndex(tab)
        else:
            self.log('warning', f'请等待当前{label}标定完成后再切换内参')

    def set_import_review(self, result, *, added_hashes=None, withheld_reason=None):
        items = result.get('items')
        if items is None:
            items = [dict(path=record['image_path'], image_sha256=record['image_sha256'], status='added',
                          serial=record.get('serial')) for record in result['records']]
            items += [dict(item, status='rejected') for item in result['rejected']]
        self.calibration_import_rows = []
        for original in items:
            item = dict(original)
            if item['status'] != 'rejected' and withheld_reason:
                item.update(status='withheld', reason=withheld_reason)
            elif item['status'] == 'added' and added_hashes is not None and item['image_sha256'] not in added_hashes:
                item.update(status='duplicate', reason='图像内容已在当前数据集中')
            self.calibration_import_rows.append(item)
        self.import_review_button.setVisible(bool(self.calibration_import_rows))
        self.refresh_calibration_actions()

    def review_import(self):
        if self.analysis is not None or self.closing or not self.calibration_import_rows:
            return
        from .import_review_dialog import ImportReviewDialog
        dialog = ImportReviewDialog(self.calibration_import_rows, self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def import_images(self):
        if self.analysis is not None:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "选择原始标定图像", str(ROOT / "captures"),
                                               "Images (*.png *.bmp *.jpg *.jpeg *.tif *.tiff)")
        if not paths: return
        self.start_analysis('import', dict(paths=paths, known_hashes={r['image_sha256'] for r in self.calibration_records}))

    def clear_calibration(self):
        if self.analysis is None and not self.closing:
            self.change_dataset([], set(), '清空数据集')

    def selected_calibration_hashes(self):
        return {self.board_table.item(index.row(), 0).data(Qt.UserRole)
                for index in self.board_table.selectionModel().selectedRows()
                if not self.board_table.isRowHidden(index.row()) and self.board_table.item(index.row(), 0) is not None}

    def refresh_calibration_actions(self):
        if not hasattr(self, 'calibrate_button'):
            return
        hashes = {record["image_sha256"] for record in self.calibration_records}
        fit_count = len(hashes - self.calibration_holdout)
        holdout_count = len(hashes & self.calibration_holdout)
        self.calibration_counts.setText(f"求解 {fit_count} 张 · 留出 {holdout_count} 张")
        selected = self.selected_calibration_hashes()
        visible = sum(not self.board_table.isRowHidden(row) for row in range(self.board_table.rowCount()))
        selected_rows = sum(not self.board_table.isRowHidden(index.row()) for index in self.board_table.selectionModel().selectedRows())
        self.dataset_selection.setText(f'显示 {visible}/{len(self.calibration_records)} 张 · 选中 {selected_rows} 张')
        for control, label in ((self.dataset_undo_button, self.dataset_history.undo_label),
                               (self.dataset_redo_button, self.dataset_history.redo_label)):
            control.setEnabled(bool(label) and self.analysis is None and not self.closing)
            control.setToolTip(label or '没有可恢复的编辑；切换工作方案后清空记录。')
        self.holdout_button.setText("移回求解集" if selected and selected <= self.calibration_holdout else "设为留出验证")
        self.holdout_button.setEnabled(bool(selected) and self.analysis is None)
        self.remove_calibration_button.setEnabled(bool(selected) and self.analysis is None)
        self.import_calibration_button.setEnabled(self.analysis is None)
        self.clear_calibration_button.setEnabled(self.analysis is None)
        self.load_intrinsics_button.setEnabled(self.analysis is None)
        self.import_review_button.setEnabled(self.analysis is None and not self.closing and bool(self.calibration_import_rows))
        for field in (self.board_target, self.board_columns, self.board_rows, self.board_square):
            field.setEnabled(self.analysis is None)
        valid_size = self.board_columns.value() >= 3 and self.board_rows.value() >= 3 and self.board_square.value() > 0
        self.dataset_check_button.setEnabled(bool(self.calibration_records) and self.analysis is None and not self.closing
                                            and self.board_columns.value() >= 3 and self.board_rows.value() >= 3)
        checked = self.dataset_inspection_result
        self.dataset_check_review.setEnabled(checked is not None and self.analysis is None and not self.closing)
        stale = checked is not None and checked['selection_key'] != self.dataset_check_key()
        self.dataset_check_review.setText('查看上次检查（设置已变）' if stale else '查看检查明细')
        if getattr(self, '_dataset_compatibility_revision', None) != self.intrinsics_context_revision:
            from .calibration_dataset import dataset_compatibility
            self._dataset_compatibility = dataset_compatibility(self.calibration_records)
            self._dataset_compatibility_revision = self.intrinsics_context_revision
            self.dataset_readiness.setText(self._dataset_compatibility['text'])
        self.calibrate_button.setEnabled(fit_count >= 8 and valid_size and self.analysis is None
                                        and self._dataset_compatibility['compatible'])
        self.calibrate_button.setToolTip('' if self._dataset_compatibility['compatible'] else self._dataset_compatibility['text'])
        self.refresh_intrinsics_context()

    def dataset_check_key(self):
        from .dataset_inspection import inspection_key
        revision = (self.intrinsics_context_revision, self.board_columns.value(), self.board_rows.value(),
                    self.board_target.currentData())
        if getattr(self, '_dataset_check_key_revision', None) != revision:
            self._dataset_check_key = inspection_key(self.calibration_records, self.calibration_holdout,
                int(self.board_columns.value()), int(self.board_rows.value()), self.board_target.currentData())
            self._dataset_check_key_revision = revision
        return self._dataset_check_key

    def inspect_calibration_dataset(self):
        if self.analysis is not None or self.closing or not self.calibration_records: return
        import copy
        self.dataset_check_status.setText('正在核对原图并检测靶标；可取消，原有数据和结果保留。')
        self.start_analysis('dataset_inspect', dict(records=copy.deepcopy(self.calibration_records),
            holdout_hashes=set(self.calibration_holdout), columns=int(self.board_columns.value()),
            rows=int(self.board_rows.value()), target_type=self.board_target.currentData()))

    def review_calibration_dataset(self):
        if self.analysis is not None or self.closing or self.dataset_inspection_result is None: return
        from .dataset_inspection_dialog import DatasetInspectionDialog
        dialog = DatasetInspectionDialog(self.dataset_inspection_result,
            stale=self.dataset_inspection_result['selection_key'] != self.dataset_check_key(), parent=self)
        dialog.open_record.connect(self.view_record)
        dialog.exec_()

    def refresh_intrinsics_context(self, *, force=False):
        if not hasattr(self, 'use_intrinsics_button'): return
        key = (id(self.last_calibration), self.intrinsics_context_revision, self.board_target.currentData(),
               self.board_columns.value(), self.board_rows.value(), self.board_square.value(), self.intrinsics_file_problem)
        if force or key != self.intrinsics_context_key:
            from .intrinsics_context import compare_selection
            self.intrinsics_context_state, text = compare_selection(self.last_calibration, self.calibration_records,
                self.calibration_holdout, self.board_target.currentData(), self.board_columns.value(),
                self.board_rows.value(), self.board_square.value())
            if self.intrinsics_file_problem: text = '报告文件无法确认，请重新载入；下方仍显示先前报告。'
            self.intrinsics_context_label.setText(text)
            self.intrinsics_context_key = key
        idle = self.analysis is None and not self.closing
        self.saved_intrinsics.set_available(idle)
        self.open_intrinsics_button.setEnabled(idle and self.last_calibration is not None)
        self.use_intrinsics_button.setEnabled(idle and self.last_calibration is not None and not self.intrinsics_file_problem)
        self.use_axis_intrinsics_button.setEnabled(self.use_intrinsics_button.isEnabled())
        self.use_intrinsics_button.setText('用于光平面' if self.intrinsics_context_state == 'matching' else '使用已有内参')

    def toggle_calibration_holdout(self):
        if self.analysis is not None or self.closing: return
        selected = self.selected_calibration_hashes()
        holdout = self.calibration_holdout - selected if selected <= self.calibration_holdout else self.calibration_holdout | selected
        self.change_dataset(self.calibration_records, holdout, '调整求解与留出分组')

    def remove_selected_calibration(self):
        if self.analysis is not None or self.closing: return
        rows = {index.row() for index in self.board_table.selectionModel().selectedRows() if not self.board_table.isRowHidden(index.row())}
        records = [record for row, record in enumerate(self.calibration_records) if row not in rows]
        holdout = self.calibration_holdout & {record['image_sha256'] for record in records}
        self.change_dataset(records, holdout, '移出选中图像')

    def change_dataset(self, records, holdout, label):
        try:
            retained = self.dataset_history.record(self.calibration_records, self.calibration_holdout, records, holdout, label)
            if not retained: self.log('warning', '本次数据量超出撤销容量，数据集已更新，原图保留。')
        except (TypeError, ValueError, OverflowError) as exc:
            self.dataset_history.clear()
            self.log('warning', '撤销记录未保存：' + str(exc))
        self.calibration_records, self.calibration_holdout = list(records), set(holdout)
        self.refresh_calibration_table()

    def undo_dataset(self, *, redo=False):
        if self.analysis is not None or self.closing: return
        label = self.dataset_history.redo_label if redo else self.dataset_history.undo_label
        try: restored = self.dataset_history.restore(self.calibration_records, self.calibration_holdout, redo=redo)
        except (ValueError, TypeError) as exc:
            self.log('warning', str(exc)); self.refresh_calibration_actions(); return
        if restored:
            self.calibration_records, self.calibration_holdout = restored
            self.refresh_calibration_table()
            self.log('info', ('已重做：' if redo else '已撤销：') + label + '；原图文件保持不变。')

    def filter_calibration_rows(self):
        if not hasattr(self, 'board_table'): return
        query, role = self.calibration_search.text().casefold(), self.calibration_role_filter.currentIndex()
        self.board_table.blockSignals(True)
        for row, record in enumerate(self.calibration_records):
            held = record['image_sha256'] in self.calibration_holdout
            visible = (query in (record['image_path'] + ' ' + str(record.get('serial', ''))).casefold()
                       and (role == 0 or role == 1 and not held or role == 2 and held))
            self.board_table.setRowHidden(row, not visible)
            if not visible:
                self.board_table.selectionModel().select(self.board_table.model().index(row, 0),
                    QItemSelectionModel.Deselect | QItemSelectionModel.Rows)
        self.board_table.blockSignals(False)
        self.refresh_calibration_actions()

    def refresh_calibration_table(self):
        self.intrinsics_context_revision += 1
        selected = {self.board_table.item(index.row(), 0).data(Qt.UserRole + 1)
                    for index in self.board_table.selectionModel().selectedRows()
                    if not self.board_table.isRowHidden(index.row()) and self.board_table.item(index.row(), 0) is not None}
        self.board_table.blockSignals(True)
        self.board_table.setRowCount(len(self.calibration_records))
        self.board_table.clearSelection()
        occurrences = {}
        for row, record in enumerate(self.calibration_records):
            key = json.dumps([record['image_sha256'], record['image_path'], record.get('frame_id')])
            occurrence = occurrences.get(key, 0); occurrences[key] = occurrence + 1
            identity = key + ':' + str(occurrence)
            for col, value in enumerate([Path(record["image_path"]).name,
                                        f"{record.get('width', '?')} × {record.get('height', '?')}",
                                        {"demo": "演示", "hardware": "硬件", "import": "导入"}.get(record.get("source"), "未知"),
                                        "留出验证" if record["image_sha256"] in self.calibration_holdout else "求解"]):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if col == 0:
                    item.setToolTip(record["image_path"])
                    item.setData(Qt.UserRole, record['image_sha256'])
                    item.setData(Qt.UserRole + 1, identity)
                elif col == 2:
                    item.setToolTip('相机：' + str(record.get('serial') or '未记录') +
                                    ('\n已核对同名采集元数据与原图哈希' if record.get('capture_metadata') else ''))
                self.board_table.setItem(row, col, item)
            if identity in selected:
                self.board_table.selectionModel().select(self.board_table.model().index(row, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows)
        self.board_table.blockSignals(False)
        self.filter_calibration_rows()
        self.refresh_controls()

    def run_calibration(self):
        if not self.board_square.value():
            self.log("error", "请填写实测方格边长或圆心间距，单位mm")
            return
        self.start_analysis("calibrate", {"records": list(self.calibration_records),
            "holdout_hashes": set(self.calibration_holdout),
            "columns": int(self.board_columns.value()), "rows": int(self.board_rows.value()),
            "target_type": self.board_target.currentData(),
            "square_mm": float(self.board_square.value())})

    def refresh_sessions(self):
        self.session_catalog.refresh()

    def selected_session(self):
        row = self.session_table.currentRow()
        cell = self.session_table.item(row, 0) if row >= 0 else None
        directory = cell.data(Qt.UserRole) if cell else None
        return next((item for item in self.session_items if item['directory'] == directory), None)

    def show_session_detail(self):
        item = self.selected_session()
        if not item:
            self.session_directory.clear()
            self.session_directory.setToolTip('')
            self.session_detail.setText('选择会话可查看目录与记录状态。')
            return
        self.session_directory.setText(item['directory'])
        self.session_directory.setCursorPosition(0)
        self.session_directory.setToolTip(item['directory'])
        detail = item.get('catalog_error') or ('清单末行尚未完整，可能仍在写入；仅统计完整记录。'
                  if item.get('manifest_interrupted') else '清单可读取；原图将在标定或重建时校验。')
        if item.get('catalog_error'):
            detail += '\n图像数量仅来自已读取的完整清单记录。'
        self.session_detail.setText((item['title'] + '\n' if item.get('title') else '') + detail)

    def open_selected_session(self):
        item = self.selected_session()
        if item: QDesktopServices.openUrl(QUrl.fromLocalFile(item["directory"]))
        else: self.log("warning", "请先选择一个会话")

    def audit_selected_session(self):
        if self.closing: return
        item = self.selected_session()
        if not item:
            self.log('warning', '请先选择一个采集会话'); return
        self.open_session_audit(item['directory'])

    def audit_capture_session(self):
        if not self.capture_audit_button.isEnabled(): return
        outcome = self.capture_control.last_outcome
        if outcome and outcome.get('session_directory'):
            self.open_session_audit(outcome['session_directory'])

    def open_session_audit(self, directory):
        from .session_audit_dialog import SessionAuditDialog
        dialog = SessionAuditDialog(directory, self)
        try: dialog.exec_()
        finally: dialog.deleteLater()

    def review_selected_session(self):
        if self.closing or self.stage_state.get('busy') or self.scan_page.is_running():
            self.log('warning', '请等待当前运动或扫描结束后再浏览历史原图。')
            return
        item = self.selected_session()
        if not item:
            self.log('warning', '请先选择一个采集会话')
            return
        from .session_review_dialog import SessionReviewDialog
        dialog = SessionReviewDialog(item['directory'], self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def session_to_calibration(self):
        if self.stage_state.get('busy') or self.scan_page.is_running():
            self.log('warning', '请等待当前运动或扫描结束后再选择历史原图。')
            return
        if self.analysis is not None or self.closing:
            self.log('warning', '请等待当前标定或导入任务结束后再切换会话。')
            return
        item = self.selected_session()
        if not item:
            self.log("warning", "请先选择一个会话")
            return
        from .session_review_dialog import SessionReviewDialog
        dialog = SessionReviewDialog(item['directory'], self, allow_selection=True)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            self.import_session_records(item['directory'], dialog.selected_records, dialog.transfer_mode)
        finally:
            dialog.deleteLater()

    def import_session_records(self, directory, records, mode):
        if self.analysis is not None or self.closing or not records or mode not in ('append', 'replace'):
            return
        from copy import deepcopy
        from .dataset_history import snapshot
        self.start_analysis('session_import', dict(directory=str(directory), selected=deepcopy(records), mode=mode,
            expected_dataset=snapshot(self.calibration_records, self.calibration_holdout)[0]))
        self.calibration_tabs.setCurrentIndex(0)
        self.nav.button(1).setChecked(True)
        self.switch_page(1)

    def session_to_reconstruction(self):
        item = self.selected_session()
        if not item:
            self.log('warning', '请先选择一个采集会话')
            return
        manifest = Path(item['directory']) / 'manifest.jsonl'
        if not manifest.is_file():
            self.log('warning', '所选会话没有原图清单')
            return
        if self.reconstruction_page.set_manifest(manifest):
            self.nav.button(self.RECONSTRUCTION_INDEX).setChecked(True)
            self.switch_page(self.RECONSTRUCTION_INDEX)
        else:
            self.log('warning', '请等待当前重建完成后再切换输入')

    def on_reconstruction_completed(self, result):
        count = result['vertex_count']
        if count:
            action = '已有重建结果已载入' if result.get('viewer_reopened') else '重建完成'
            self.log('success', f'{action} · {count:,} 点')
        else:
            self.log('warning', '重建未生成可用点云，请查看逐帧报告')

    def laser_to_reconstruction(self, result):
        intrinsics = result.get('viewer_intrinsics_path') or result.get('inputs', {}).get('intrinsics', {}).get('path')
        if self.reconstruction_page.set_laser_calibration(result['result_path'], intrinsics,
                                                         result.get('viewer_report_sha256')):
            self.nav.button(self.RECONSTRUCTION_INDEX).setChecked(True)
            self.switch_page(self.RECONSTRUCTION_INDEX)
        else:
            self.log('warning', '请等待当前重建完成后再切换光平面报告')

    def diagnostics(self, *, include_events=True):
        from .diagnostics import MAX_EVENTS, MAX_MESSAGE_CHARS
        result = {"schema_version": 1, "kind": "luma_diagnostics", "created_utc": utc_now(), "mode": "demo" if self.demo else "hardware",
                "application_version": APP_VERSION, "build": self.runtime_build, "data_root": str(ROOT),
                "runtime": dict(python=sys.version, platform=sys.platform, frozen=bool(getattr(sys, 'frozen', False))),
                "runtime_error": self.runtime_errors.state() if getattr(self, 'runtime_errors', None) else None,
                "camera": self.camera_state, "stage": self.stage_state,
                "last_camera_discovery": self.last_camera_discovery,
                "hardware_scan_readiness": self.scan_page.hardware_readiness,
                "last_stage_operation": getattr(self, "last_stage_result", None),
                "last_manual_capture": self.capture_control.last_outcome,
                "last_camera_capture_check": self.capture_check_dialog.report if self.capture_check_dialog else None,
                "work_recovery": (dict(path=str(self.work_document.recovery_path),
                    writing=self.work_document.recovery_worker is not None,
                    pending_changes=self.work_document.pending_snapshot is not None,
                    last_success_utc=self.work_document.last_recovery_utc,
                    last_error=self.work_document.last_recovery_error)
                    if getattr(self, 'work_document', None) else None),
                "session_directory": str(self.sessions.directory) if self.sessions.directory else None,
                "roi": self.canvas.roi, "recent_events": self.logs,
                "event_retention": dict(total_received=self.log_total, retained=len(self.logs),
                    omitted=self.log_total - len(self.logs), truncated_messages=self.log_truncated,
                    max_events=MAX_EVENTS, max_message_chars=MAX_MESSAGE_CHARS,
                    scope='current_window', timestamps='UTC', view_filters_applied=False),
                "active_tasks": dict(analysis=self.analysis.action if self.analysis else None,
                    manual_capture_request=self.capture_control.pending,
                    camera_capture_check=self.camera_capture_check_running(),
                    image_review=self.image_review.worker is not None,
                    reconstruction=self.reconstruction_page.worker is not None,
                    laser_calibration=self.laser_calibration_page.worker is not None,
                    axis_calibration=self.axis_calibration_page.worker is not None,
                    scan=self.scan_page.worker is not None),
                "raw_images_included": False}
        result['task_progress_snapshots'] = dict(
            scope='current_window_latest_task_per_section', outcome='see_task_status_and_events',
            intrinsics=self.calibration_progress.snapshot(), reconstruction=self.reconstruction_page.progress.snapshot(),
            laser_calibration=self.laser_calibration_page.progress.snapshot(),
            axis_calibration=self.axis_calibration_page.progress.snapshot(), scan=self.scan_page.progress.snapshot())
        if not include_events:
            result.pop('recent_events')
        return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))

    def refresh_diagnostic_text(self):
        self.diagnostic_text.setPlainText(json.dumps(self.diagnostics(include_events=False), ensure_ascii=False, indent=2))

    def copy_diagnostics(self):
        QApplication.clipboard().setText(json.dumps(self.diagnostics(), ensure_ascii=False, indent=2))
        self.log("success", "诊断状态已复制")

    def export_diagnostics(self):
        if self.diagnostic_export_worker is not None or self.closing: return
        filename, _ = QFileDialog.getSaveFileName(self, '导出当前诊断快照', str(ROOT / ('diagnostics_' + run_id() + '.json')),
                                                '诊断快照 (*.json)')
        if not filename: return
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix('.json')
            if path.exists():
                self.diagnostic_export_status.setText('追加 .json 后文件已存在，请重新选择完整文件名。'); return
        self.export_diagnostics_to(path, overwrite=path.exists())

    def export_diagnostics_to(self, path, *, overwrite=False):
        if self.diagnostic_export_worker is not None or self.closing: return False
        from .diagnostics import DiagnosticExportWorker
        try:
            snapshot = self.diagnostics()
        except (ValueError, TypeError) as exc:
            self.diagnostic_export_failed(str(exc))
            return False
        worker = DiagnosticExportWorker(path, snapshot, overwrite, self)
        self.diagnostic_export_worker = worker
        worker.completed.connect(self.diagnostic_export_completed)
        worker.failed.connect(self.diagnostic_export_failed)
        worker.cancelled.connect(lambda: self.diagnostic_export_status.setText('诊断导出已取消，已有文件保持不变。'))
        worker.finished.connect(self.diagnostic_export_finished)
        self.diagnostic_export_button.setEnabled(False)
        self.diagnostic_export_status.setText('正在后台保存点击导出时的诊断快照…')
        worker.start()
        return True

    def diagnostic_export_completed(self, result):
        self.diagnostic_export_path.setText(result['path']); self.diagnostic_export_path.show()
        self.diagnostic_export_status.setText(f'已导出 {result["events"]} 条保留事件及设备状态；未按界面筛选裁剪。')
        self.log('success', '诊断已导出：' + result['path'])

    def diagnostic_export_failed(self, error):
        self.diagnostic_export_status.setText('诊断未导出，已有文件保持不变：' + error)
        self.log('error', '诊断导出失败：' + error)

    def diagnostic_export_finished(self):
        worker, self.diagnostic_export_worker = self.diagnostic_export_worker, None
        worker.deleteLater()
        self.diagnostic_export_button.setEnabled(not self.closing)

    def pause_log_view(self, paused):
        self.log_view_snapshot = list(self.logs) if paused else None
        self.refresh_log_view()

    def log_view_events(self):
        from .diagnostics import filtered_events
        events = self.log_view_snapshot if self.log_view_snapshot is not None else self.logs
        return filtered_events(events, self.log_level.currentData(), self.log_search.text())

    def refresh_log_view(self):
        from .diagnostics import event_text
        events = self.log_view_events()
        bar = self.full_log.verticalScrollBar(); position = bar.value(); at_end = position == bar.maximum()
        self.full_log.setPlainText(event_text(events))
        bar.setValue(bar.maximum() if at_end else min(position, bar.maximum()))
        self.log_copy_button.setEnabled(bool(events))
        self.log_summary.setText(f'显示 {len(events)} 条 · 当前保留 {len(self.logs)}/{self.log_total} 条 · 时间 UTC'
            + (' · 已暂停显示，后台仍记录；导出使用最新保留事件' if self.log_view_snapshot is not None else ''))

    def copy_log_view(self):
        from .diagnostics import event_text
        QApplication.clipboard().setText(event_text(self.log_view_events()))

    def choose_data_directory(self):
        if self.closing or not self.data_directory_button.isEnabled(): return
        from .data_directory_dialog import DataDirectoryDialog
        dialog = DataDirectoryDialog(ROOT, self.demo, self.theme_name, self)
        try: dialog.exec_()
        finally: dialog.deleteLater()

    def open_other_mode(self):
        command = launch_command(demo=not self.demo, theme=self.theme_name, root=ROOT)
        subprocess.Popen(command, cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def log(self, level, message):
        from .diagnostics import MAX_EVENTS, MAX_MESSAGE_CHARS
        message = str(message)
        if len(message) > MAX_MESSAGE_CHARS:
            suffix = '…（事件过长，已截断）'
            message = message[:MAX_MESSAGE_CHARS - len(suffix)] + suffix
            self.log_truncated += 1
        timestamp = datetime.now().strftime("%H:%M:%S")
        marks = {"info": "INFO", "success": "OK", "error": "ERROR", "warning": "NOTE"}
        line = f"{timestamp}  {marks.get(level, '·')}  {message}"
        self.logs.append({"utc": utc_now(), "level": level, "message": message})
        self.log_total += 1
        self.logs = self.logs[-MAX_EVENTS:]
        self.small_log.appendPlainText(line)
        if not self.log_refresh_timer.isActive(): self.log_refresh_timer.start(150)
        self.toast_label.setText(str(message)[:60])
        label_style(self.toast_label, "color:" + ("#f1b580" if level in ("error", "warning") else ACCENT) + "; font-size:8pt;")

    def closeEvent(self, event):
        if self.work_document:
            self.work_document.timer.stop()
            if self.work_document.recovery_worker is not None:
                event.ignore()
                self.work_document.recovery_status('正在完成恢复记录，完成后关闭…')
                QTimer.singleShot(100, self.close)
                return
        if self.work_document and not self.discard_recovery_on_close and not self.work_document.checkpoint():
            choice = QMessageBox.warning(self, '工作记录未保存',
                                         '自动恢复记录保存失败。取消关闭后可将工作方案另存到可写目录。',
                                         QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel)
            if choice != QMessageBox.Discard:
                self.work_document.timer.start()
                event.ignore()
                return
            self.discard_recovery_on_close = True
        if self.background_work_running():
            event.ignore()
            if not self.closing:
                self.closing = True
                self.image_review.invalidate()
                if self.diagnostic_export_worker is not None:
                    self.diagnostic_export_worker.cancel_event.set()
                self.session_catalog.close()
                self.refresh_controls()
                self.servo_monitor.motion_controls.set_state(self.stage_state, closing=True)
                self.reconstruction_page.set_closing()
                self.laser_calibration_page.set_closing()
                self.axis_calibration_page.set_closing()
                self.calibration_workflow_page.set_closing()
                self.scan_page.set_closing()
                self.stereo_page.set_closing()
                # Let the scan owner release its camera before the SDK thread exits.
                if not self.scan_page.is_running():
                    self.camera.shutdown()
                self.calibration_progress.request_cancel()
                self.stage.shutdown()
                self.log("info", "正在关闭设备与工作线程…")
                self.close_timer = QTimer(self)
                self.close_timer.timeout.connect(self.try_close)
                self.close_timer.start(100)
        else:
            event.accept()

    def try_close(self):
        if not self.scan_page.is_running():
            self.camera.shutdown()
        if not self.background_work_running():
            self.close_timer.stop()
            self.close()

    def background_work_running(self):
        return (self.camera.isRunning() or self.stage.isRunning()
                or (getattr(self, 'runtime_errors', None) and self.runtime_errors.worker is not None)
                or (self.work_document and self.work_document.recovery_worker is not None)
                or (self.analysis and self.analysis.isRunning()) or self.reconstruction_page.is_running()
                or self.laser_calibration_page.is_running() or self.axis_calibration_page.is_running()
                or self.calibration_workflow_page.is_running()
                or self.scan_page.is_running() or (self.stereo_page.job and not self.stereo_page.job[1].done())
                or self.session_catalog.worker is not None
                or self.diagnostic_export_worker is not None or self.image_review.worker is not None)
