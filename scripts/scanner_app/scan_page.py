"""Scan planning, durable progress and explicit resume; no unaccepted physical motion."""
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QAbstractItemView, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QGridLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .core import ROOT, utc_now
from .scan_camera import WorkerScanCamera
from .camera_window import require_full_window
from .device_health import stage_connection_issue
from .scan_job import DemoScanStage, ScanJob, ScanPlan, check_scan_storage_writable, run_scan
from .task_control import TaskCancelled, checkpoint
from .task_progress import TaskProgress
from .widgets import WrappingCard
from .scan_history import read_scan_history, history_summary
from .scan_draft import DEFAULT_DRAFT, validate_draft, draft_angles, save_draft, load_draft
from .storage_capacity import capacity_snapshot, scan_budget, format_bytes
from .scan_review import review_scan


class ScanWorker(QThread):
    progress = pyqtSignal(int, int, str)
    reviewed = pyqtSignal(object, list)
    completed = pyqtSignal(dict, list)
    failed = pyqtSignal(str)
    storage_checked = pyqtSignal(dict)

    def __init__(self, *, source, path=None, job=None, camera=None, parent=None, storage_remaining=None, handoff=False, expected_identity=None):
        super().__init__(parent)
        self.source, self.path, self.job, self.camera = source, path, job, camera
        self.cancel_event = Event()
        self.storage_remaining = storage_remaining
        self.handoff = handoff
        self.expected_identity = expected_identity

    def run(self):
        try:
            if self.storage_remaining is not None:
                checkpoint(self.cancel_event)
                result = capacity_snapshot(self.job.directory,
                    scan_budget(self.job.plan.image_size, self.storage_remaining))
                if result['enough'] and self.storage_remaining:
                    checkpoint(self.cancel_event)
                    try:
                        check_scan_storage_writable(self.job.directory)
                    except OSError as exc:
                        result['write_error'] = str(exc)
                    else:
                        result['write_probe_passed'] = True
                checkpoint(self.cancel_event)
                self.storage_checked.emit(result)
                return
            if self.path is not None:
                job, records = review_scan(self.path, self.source, expected=self.job,
                    expected_identity=self.expected_identity, cancel_event=self.cancel_event, progress=self.progress.emit)
                self.reviewed.emit(job, records)
                return
            if self.source != 'demo' or self.job.plan.source != 'demo':
                raise ValueError('实机自动扫描等待台面定角验收；当前没有已验收的定位适配器')
            result = run_scan(self.job, DemoScanStage(), WorkerScanCamera(self.camera, self.cancel_event),
                              self.cancel_event, self.progress.emit)
            # An ambiguous manifest write is surfaced instead of suggesting a blind resume.
            records = self.job.committed()
            self.job.history = read_scan_history(self.job)
            self.completed.emit(result, records)
        except TaskCancelled:
            self.failed.emit('已取消核对，未启动设备动作')
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)


class ScanPage(QWidget):
    busy_changed = pyqtSignal()
    message = pyqtSignal(str, str)
    use_manifest = pyqtSignal(str)

    def __init__(self, camera, demo=False, root=None):
        super().__init__()
        self.camera, self.demo, self.root = camera, demo, root
        self.job = self.worker = None
        self.records = []
        self.history = []
        self.records_current = True
        self.pending_manifest = None
        self.camera_state, self.frame_metadata, self.stage_state = {}, {}, {}
        self.hardware_readiness = None
        self.closing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        body = QHBoxLayout()
        body.setSpacing(16)
        layout.addLayout(body, 1)
        self.plan_card = WrappingCard('扫描计划草稿', '可离线编辑、保存和预览。创建任务时绑定相机参数；此处编辑不修改右侧已有任务。')
        self.plan_card.setMaximumWidth(430)
        form = QFormLayout()
        self.start_angle = self.number(-1e6, 1e6, 0., ' °')
        self.step_angle = self.number(-360, 360, 5., ' °')
        self.count = QSpinBox()
        self.count.setRange(1, 10000)
        self.count.setValue(12)
        self.settle = self.number(.1, 60, .3, ' s')
        self.tolerance = self.number(.001, 180, .05, ' °')
        self.stability = self.number(.001, 180, .01, ' °')
        for caption, field in (('起始角度', self.start_angle), ('每站增量', self.step_angle),
                               ('站点数量', self.count), ('连续停稳时间', self.settle),
                               ('到位容差', self.tolerance), ('停稳波动范围', self.stability)):
            form.addRow(caption, field)
        self.plan_card.box.addLayout(form)
        self.draft_fields = dict(start_angle_deg=self.start_angle, step_angle_deg=self.step_angle,
                                 station_count=self.count, settle_s=self.settle,
                                 angle_tolerance_deg=self.tolerance, stability_deg=self.stability)
        self.draft_summary = QLabel('')
        self.draft_summary.setWordWrap(True); self.draft_summary.setTextFormat(Qt.PlainText)
        self.draft_summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plan_card.box.addWidget(self.draft_summary)
        draft_actions = QGridLayout()
        self.preview_plan_button = QPushButton('预览站点')
        self.preview_plan_button.clicked.connect(self.preview_plan)
        self.save_plan_button = QPushButton('保存计划…')
        self.save_plan_button.clicked.connect(self.choose_save_plan)
        self.load_plan_button = QPushButton('载入计划…')
        self.load_plan_button.clicked.connect(self.choose_load_plan)
        self.reset_plan_button = QPushButton('恢复默认草稿')
        self.reset_plan_button.clicked.connect(lambda: self.apply_draft(DEFAULT_DRAFT))
        for index, button in enumerate((self.preview_plan_button, self.save_plan_button,
                                         self.load_plan_button, self.reset_plan_button)):
            draft_actions.addWidget(button, index // 2, index % 2)
        self.plan_card.box.addLayout(draft_actions)
        self.draft_status = QLabel('计划文件只保存角度与停稳设置，不包含设备连接或启动指令。')
        self.draft_status.setWordWrap(True); self.draft_status.setTextFormat(Qt.PlainText)
        self.draft_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plan_card.box.addWidget(self.draft_status)
        self.identity = QLabel('连接相机并取得一帧后，可创建绑定当前曝光参数的计划。')
        self.identity.setWordWrap(True)
        self.identity.setTextFormat(Qt.PlainText)
        self.plan_card.box.addWidget(self.identity)
        illumination = QFormLayout()
        self.laser_id = QLineEdit()
        self.laser_id.setMaxLength(64)
        self.laser_id.setPlaceholderText('例如 line_1，留空为未标注')
        self.laser_id.setToolTip('填写本任务中由操作者确认开启的单路激光编号，需与光平面标定一致。')
        illumination.addRow('开光激光编号', self.laser_id)
        self.plan_card.box.addLayout(illumination)
        actions = QHBoxLayout()
        self.create_button = QPushButton('创建扫描任务')
        self.create_button.clicked.connect(self.create_job)
        self.load_button = QPushButton('打开已有任务…')
        self.load_button.clicked.connect(self.choose_job)
        actions.addWidget(self.create_button)
        actions.addWidget(self.load_button)
        actions.addStretch()
        self.plan_card.box.addLayout(actions)
        self.catalog_button = QPushButton('扫描任务库…')
        self.catalog_button.clicked.connect(self.open_catalog)
        self.plan_card.box.addWidget(self.catalog_button)
        self.plan_card.box.addStretch()
        body.addWidget(self.plan_card, 1)
        task = WrappingCard('任务进度', '已完成站点保留；继续任务会先核对原图，再定位到下一站。')
        self.plan_summary = QLabel('任务创建后显示相机、角度范围和停稳条件。')
        self.plan_summary.setWordWrap(True)
        self.plan_summary.setTextFormat(Qt.PlainText)
        task.box.addWidget(self.plan_summary)
        self.status = QLabel('尚未创建扫描任务')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        task.box.addWidget(self.status)
        self.verification_label = QLabel('打开任务或转到重建前，会核对已保存站点；不启动设备动作。')
        self.verification_label.setWordWrap(True); self.verification_label.setTextFormat(Qt.PlainText)
        self.verification_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        task.box.addWidget(self.verification_label)
        self.history_label = QLabel(''); self.history_label.setWordWrap(True); self.history_label.setTextFormat(Qt.PlainText)
        self.history_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        task.box.addWidget(self.history_label)
        self.readiness = QLabel('演示任务使用合成台面角度与模拟图像，不能验证实物扫描精度。' if demo else
                                '实机自动扫描尚不可用：需先验收台面定角与停稳，当前已验收的是电机定时点动。')
        self.readiness.setWordWrap(True)
        self.readiness.setTextFormat(Qt.PlainText)
        task.box.addWidget(self.readiness)
        self.storage_label = QLabel('创建或打开任务后，可检查剩余站点的存储空间。')
        self.storage_label.setWordWrap(True); self.storage_label.setTextFormat(Qt.PlainText)
        self.storage_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        task.box.addWidget(self.storage_label)
        self.storage_button = QPushButton('检查扫描存储')
        self.storage_button.clicked.connect(self.check_storage)
        self.storage_button.setToolTip('查询磁盘空间，并用临时文件检查原图目录能否写入。')
        checks = QHBoxLayout()
        self.review_button = QPushButton('核对已保存站点')
        self.review_button.clicked.connect(self.review_current)
        checks.addWidget(self.review_button)
        checks.addWidget(self.storage_button)
        task.box.addLayout(checks)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['站点', '目标角度', '采集时角度', '状态'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(210)
        task.box.addWidget(self.table, 1)
        controls = QGridLayout()
        self.start_button = QPushButton('开始扫描')
        self.start_button.setObjectName('primary')
        self.start_button.clicked.connect(self.start)
        self.folder_button = QPushButton('打开任务目录')
        self.folder_button.clicked.connect(self.open_folder)
        self.reconstruct_button = QPushButton('转到重建')
        self.reconstruct_button.clicked.connect(self.send_to_reconstruction)
        controls.addWidget(self.start_button, 0, 0, 1, 2)
        controls.addWidget(self.folder_button, 1, 0)
        controls.addWidget(self.reconstruct_button, 1, 1)
        self.history_button = QPushButton('查看执行记录')
        self.history_button.clicked.connect(self.show_history)
        controls.addWidget(self.history_button, 2, 0, 1, 2)
        task.box.addLayout(controls)
        self.progress = TaskProgress()
        task.box.addWidget(self.progress)
        body.addWidget(task, 2)
        for label in (self.identity, self.plan_summary, self.status, self.readiness):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for field in self.draft_fields.values():
            field.valueChanged.connect(self.draft_edited)
        self.refresh()

    def draft_edited(self):
        self.draft_status.setText('草稿已修改，可保存计划或创建新任务。已有任务保持原计划。')
        self.draft_status.setToolTip('')
        self.refresh()

    def draft(self):
        return {key: field.value() for key, field in self.draft_fields.items()}

    def apply_draft(self, value):
        if self.worker is not None or self.closing:
            return False
        value = validate_draft(value)
        for key, field in self.draft_fields.items():
            field.blockSignals(True)
            field.setValue(value[key])
            field.blockSignals(False)
        self.draft_status.setText('草稿已更新；已有任务保持原计划。创建新任务时才绑定相机。')
        self.draft_status.setToolTip('')
        self.refresh()
        return True

    def preview_plan(self):
        if not self.preview_plan_button.isEnabled():
            return
        from .scan_plan_dialog import ScanPlanDialog
        dialog = ScanPlanDialog(self.draft(), self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def save_plan_to(self, path):
        if self.worker is not None or self.closing:
            return False
        try:
            save_draft(path, self.draft())
        except (OSError, ValueError) as exc:
            self.draft_status.setText('计划未保存：' + str(exc))
            self.draft_status.setToolTip(str(exc)); return False
        self.draft_status.setText('计划草稿已保存。')
        self.draft_status.setToolTip(str(Path(path).resolve()))
        return True

    def load_plan_from(self, path):
        if self.worker is not None or self.closing:
            return False
        try:
            value = load_draft(path)
            self.apply_draft(value)
        except (OSError, ValueError) as exc:
            self.draft_status.setText('计划未载入，当前草稿保持不变：' + str(exc))
            self.draft_status.setToolTip(str(exc)); return False
        self.draft_status.setText('计划草稿已载入；未连接设备或创建任务。')
        self.draft_status.setToolTip(str(Path(path).resolve()))
        return True

    def choose_save_plan(self):
        name, _ = QFileDialog.getSaveFileName(self, '保存扫描计划草稿',
                                             str(ROOT / 'scan_plan.scanplan.json'), '扫描计划 (*.scanplan.json)')
        if name:
            if not name.lower().endswith('.scanplan.json'):
                name += '.scanplan.json'
                if Path(name).exists():
                    self.draft_status.setText('补全扩展名后文件已存在，请重新选择完整文件名。'); return
            self.save_plan_to(name)

    def choose_load_plan(self):
        name, _ = QFileDialog.getOpenFileName(self, '载入扫描计划草稿', str(ROOT), '扫描计划 (*.scanplan.json)')
        if name:
            self.load_plan_from(name)

    @staticmethod
    def number(low, high, value, suffix):
        field = QDoubleSpinBox()
        field.setDecimals(3)
        field.setRange(low, high)
        field.setValue(value)
        field.setSuffix(suffix)
        field.setKeyboardTracking(False)
        return field

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def set_camera_state(self, state, metadata, *, stage_state=None):
        self.camera_state, self.frame_metadata = dict(state), dict(metadata)
        if stage_state is not None:
            self.stage_state = dict(stage_state)
        self.refresh()

    def update_hardware_readiness(self, camera_ready, window_error, matches):
        camera, stage = self.camera_state, self.stage_state
        if camera.get('error'):
            camera_status = dict(code='error', text='相机 · 采集或连接异常，请到工作台查看相机状态。')
        elif not camera.get('connected'):
            camera_status = dict(code='disconnected', text='相机 · 未连接，请在工作台搜索并连接。')
        elif window_error:
            camera_status = dict(code='window_invalid', text='相机 · 请恢复全幅后重新预览。')
        elif not camera_ready:
            camera_status = dict(code='awaiting_frame', text='相机 · 已连接，等待可核对的预览帧。')
        elif self.job and not matches:
            camera_status = dict(code='job_mismatch', text='相机 · 预览身份、尺寸或曝光参数与当前任务不符。')
        else:
            camera_status = dict(code='frame_available', text='相机 · 已取得当前预览帧。')

        if stage.get('control_recovery_required') == 'stop_unverified_use_physical_emergency_stop' or (
                stage.get('operation_status') == 'stop_unverified_use_physical_emergency_stop'):
            stage_status = dict(code='stop_unverified', text='转台 · 停止状态未确认，请使用物理急停。')
        elif stage.get('error') or stage.get('connection_issue'):
            issue = stage.get('connection_issue') or stage_connection_issue(stage['error'])
            stage_status = dict(code=issue['code'], text=f'转台 · {issue["title"]}。{issue["guidance"]}')
        elif not stage.get('connected'):
            stage_status = dict(code='disconnected', text='转台 · 未连接，可在工作台建立只读连接。')
        elif stage.get('feedback_valid') is not True:
            stage_status = dict(code='feedback_unknown', text='转台 · 已连接，反馈待核对。')
        elif stage.get('alarm') is None:
            stage_status = dict(code='feedback_unknown', text='转台 · 已连接，报警状态待核对。')
        elif stage['alarm']:
            stage_status = dict(code='alarm', text=f'转台 · 驱动器报警 {stage["alarm"]}，请核对面板。')
        else:
            stage_status = dict(code='feedback_available', text='转台 · 驱动器反馈已读取。')

        blocker = '自动扫描待验收 · 需要独立实测台面角度与停稳，并完成实机逐站采集。'
        self.hardware_readiness = dict(camera=camera_status, stage=stage_status,
                                       output_positioning_verified=False, automatic_scan_available=False)
        self.readiness.setText('\n'.join((camera_status['text'], stage_status['text'], blocker)))

    def refresh(self):
        busy = self.worker is not None or self.closing
        draft = self.draft()
        if getattr(self, '_checked_draft', None) != draft:
            try:
                angles = draft_angles(draft)
                self._draft_valid = True
                self.draft_summary.setText(f'{len(angles):,} 站 · {angles[0]:.3f}° → {angles[-1]:.3f}°\n'
                                           f'站间累计行程 {abs(angles[-1] - angles[0]):.3f}°'
                                           + (' · 同角度重复采集' if len(angles) > 1 and angles[0] == angles[-1] else ''))
            except ValueError as exc:
                self._draft_valid = False
                self.draft_summary.setText('草稿待调整：' + str(exc))
            self._checked_draft = draft
        valid_draft = self._draft_valid
        self.preview_plan_button.setEnabled(valid_draft and not busy)
        for button in (self.save_plan_button, self.load_plan_button, self.reset_plan_button):
            button.setEnabled(not busy)
        connected = self.camera_state.get('connected') and self.camera_state.get('frame_available')
        latest = self.frame_metadata
        camera_ready = (connected and latest.get('serial') == self.camera_state.get('serial')
                        and latest.get('width') and latest.get('height'))
        window_error = None
        if camera_ready:
            try:
                require_full_window(latest, (latest['width'], latest['height']))
            except ValueError as exc:
                window_error = str(exc)
                camera_ready = False
        self.create_button.setEnabled(bool(camera_ready and valid_draft and not busy))
        self.load_button.setEnabled(not busy)
        self.catalog_button.setEnabled(not busy)
        for field in (self.start_angle, self.step_angle, self.count, self.settle, self.tolerance, self.stability):
            field.setEnabled(not busy)
        self.laser_id.setEnabled(not busy)
        if camera_ready:
            self.identity.setText(f"{latest['serial']} · {latest['width']} × {latest['height']} · "
                                  f"曝光 {self.camera_state.get('exposure_us'):g} μs · 增益 {self.camera_state.get('gain_db'):g} dB")
        elif window_error:
            self.identity.setText('当前预览为裁剪图像或窗口读回无效。请恢复相机全幅并重新预览。')
        else:
            self.identity.setText('连接相机并取得一帧后，可创建绑定当前曝光参数的计划。')
        self.identity.setToolTip(window_error or '')
        pending = self.job is not None and len(self.records) < len(self.job.plan.angles_deg)
        matches = False
        if self.job and camera_ready:
            plan = self.job.plan
            matches = (latest.get('serial') == plan.camera_serial
                       and (latest.get('width'), latest.get('height')) == plan.image_size
                       and self.camera_state.get('exposure_us') == plan.exposure_us
                       and self.camera_state.get('gain_db') == plan.gain_db)
        self.start_button.setEnabled(bool(self.demo and camera_ready and matches and pending and self.records_current and not busy))
        if self.demo:
            self.readiness.setText('保留上次站点列表；当前文件尚未核对通过，请重新核对。' if self.job and not self.records_current else
                                   '全部站点原图已核对，可转到重建；执行结果与停止核对情况请查看记录。' if self.job and not pending else
                                   '当前相机或曝光参数与任务不符，请按任务参数设置后继续。' if self.job and not matches else
                                   '演示任务使用合成台面角度与模拟图像，不能验证实物扫描精度。')
        else:
            self.update_hardware_readiness(camera_ready, window_error, matches)
        self.start_button.setText(('站点待复核' if self.job and not self.records_current else '站点已采齐' if self.job and not pending else '继续扫描' if self.records else '开始扫描') + ('（演示）' if self.demo else ''))
        self.start_button.setToolTip('' if self.demo else self.readiness.text())
        self.folder_button.setEnabled(self.job is not None)
        self.reconstruct_button.setEnabled(bool(self.records) and not busy)
        self.history_button.setEnabled(bool(self.history) and not busy)
        self.storage_button.setEnabled(self.job is not None and not busy)
        self.review_button.setEnabled(self.job is not None and not busy)

    def create_job(self):
        if not self.create_button.isEnabled() or self.worker is not None or self.closing:
            return
        try:
            meta, state = self.frame_metadata, self.camera_state
            if not state.get('connected') or not state.get('frame_available'):
                raise ValueError('请先连接相机并取得一帧')
            plan = ScanPlan(source='demo' if self.demo else 'hardware', camera_serial=state['serial'],
                            image_size=(meta['width'], meta['height']),
                            angles_deg=draft_angles(self.draft()),
                            exposure_us=state['exposure_us'], gain_db=state['gain_db'], settle_s=self.settle.value(),
                            angle_tolerance_deg=self.tolerance.value(), stability_deg=self.stability.value(),
                            station_timeout_s=max(30., self.settle.value() + state['exposure_us'] / 1e6 + 15),
                            laser_id=self.laser_id.text().strip() or None)
            job = ScanJob.create(plan, self.root)
            self.loaded(job, [])
        except (OSError, ValueError, KeyError) as exc:
            self.fail(str(exc))

    def choose_job(self):
        filename, _ = QFileDialog.getOpenFileName(self, '打开扫描任务', str(ROOT / 'captures'), '扫描任务 (scan_job.json)')
        if filename:
            self.open_job(filename)

    def open_catalog(self):
        if self.worker is not None or self.closing: return
        from .scan_catalog_dialog import ScanCatalogDialog
        dialog=ScanCatalogDialog(self.root or ROOT/'captures/workbench','demo' if self.demo else 'hardware',self)
        try:
            if not dialog.exec_() or dialog.selected_task is None: return
            selected=dialog.selected_task
        finally:dialog.deleteLater()
        self.open_job(selected['path'],expected_identity=(selected['job_id'],selected['plan_sha256']))

    def open_job(self, path, *, expected_identity=None):
        if self.worker is not None or self.closing:
            return
        self.launch(ScanWorker(source='demo' if self.demo else 'hardware', path=path, parent=self, expected_identity=expected_identity))

    def loaded(self, job, records):
        self.job, self.records = job, records
        self.records_current = True
        self.verification_label.setText(f'最近核对 UTC：{utc_now()} · {len(records)} 站\n核对仅代表当时文件；不证明当前设备停止或实物精度。')
        if self.worker is not None and self.worker.handoff:
            if records: self.pending_manifest = str(job.directory / 'manifest.jsonl')
            else: self.verification_label.setText('核对完成：没有已保存站点，未转到重建。')
        self.history = getattr(job, 'history', [])
        self.history_label.setText(history_summary(self.history))
        plan = job.plan
        self.plan_summary.setText(f'{plan.camera_serial} · {plan.image_size[0]} × {plan.image_size[1]} · '
                                  f'曝光 {plan.exposure_us:g} μs · 增益 {plan.gain_db:g} dB\n'
                                  f'{len(plan.angles_deg)} 站 · {plan.angles_deg[0]:g}° → {plan.angles_deg[-1]:g}° · '
                                  f'停稳 {plan.settle_s:g} s · 到位 ±{plan.angle_tolerance_deg:g}°\n'
                                  + (f'开光 {plan.laser_id} · 操作者标注' if plan.laser_id else '激光状态未记录'))
        self.show_records()
        self.storage_label.setText(self.storage_estimate() + '\n可用空间尚未查询；开始及每站定位前会重新检查。')
        self.storage_label.setToolTip('')
        self.status.setText(f'已保存 {len(records)}/{len(job.plan.angles_deg)} 站 · 任务 {job.job_id[:8]}')
        self.status.setToolTip(str(job.directory))
        self.refresh()

    def show_records(self):
        self.table.setRowCount(len(self.job.plan.angles_deg))
        for index, angle in enumerate(self.job.plan.angles_deg):
            record = self.records[index] if index < len(self.records) else None
            values = (str(index + 1), f'{angle:g}°', f"{record['stage_measured_output_deg']:g}°" if record else '—',
                      ('已保存' if self.records_current else '待复核') if record else '待采集')
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip('上次核对时已保存；本次未通过，请重新核对。' if column == 3 and record and not self.records_current else text)
                self.table.setItem(index, column, item)

    def start(self):
        if not self.start_button.isEnabled():
            return
        self.launch(ScanWorker(source='demo' if self.demo else 'hardware', job=self.job,
                               camera=self.camera, parent=self))

    def storage_estimate(self):
        remaining = len(self.job.plan.angles_deg) - len(self.records)
        return ('按上次列表估计 · ' if not self.records_current else '') + f'剩余 {remaining:,} 站 · 存储预算 {format_bytes(scan_budget(self.job.plan.image_size, remaining))}'

    def check_storage(self):
        if self.job is None or self.worker is not None or self.closing:
            return
        self.storage_label.setText(self.storage_estimate() + '\n正在检查扫描存储…')
        self.storage_label.setToolTip('')
        self.launch(ScanWorker(source='demo' if self.demo else 'hardware', job=self.job,
            storage_remaining=len(self.job.plan.angles_deg) - len(self.records), parent=self))

    def show_storage(self, result):
        if not result['enough']:
            detail = '空间不足，请释放空间后重新检查。'
        elif result.get('write_error'):
            detail = '空间满足预算，但写入检查失败。\n' + result['write_error']
        elif result.get('write_probe_passed'):
            detail = '满足预算，原图目录写入检查通过。'
        else:
            detail = '站点已采齐。'
        self.storage_label.setText(self.storage_estimate() + f' · 可用 {format_bytes(result["free_bytes"])}\n'
            + detail)
        self.storage_label.setToolTip(f'{result["directory"]}\n查询时间（UTC）：{result["checked_utc"]}\n'
            '预算：每帧 Mono8 原始字节 × 1.1 + 256 KiB 元数据；另留 16 MiB。'
            '实际 PNG 和日志大小可能不同，不包含标定、点云或导出。')
        self.status.setText('存储检查完成，未启动采集或运动。')

    def launch(self, worker):
        self.worker = worker
        self.pending_manifest = None
        worker.reviewed.connect(self.loaded)
        worker.completed.connect(self.completed)
        worker.failed.connect(self.fail)
        worker.storage_checked.connect(self.show_storage)
        worker.progress.connect(self.on_progress)
        worker.finished.connect(self.finished)
        self.progress.start(worker.cancel_event)
        worker.start()
        self.refresh()
        self.busy_changed.emit()

    def on_progress(self, done, total, message):
        self.progress.update_progress(done, total, message)
        self.status.setText(message)
        if self.worker is not None and self.worker.path is not None: return
        for row in range(min(done, self.table.rowCount())):
            self.table.item(row, 3).setText('已保存')
        if done < self.table.rowCount():
            self.table.selectRow(done)

    def completed(self, result, records):
        self.records = records
        self.records_current = True
        self.verification_label.setText(f'最近核对 UTC：{utc_now()} · {len(records)} 站\n转到重建时将再次核对任务、清单与原图。')
        self.history = getattr(self.job, 'history', [])
        self.history_label.setText(history_summary(self.history))
        self.show_records()
        self.storage_label.setText(self.storage_estimate() + '\n可用空间需重新查询。')
        self.storage_label.setToolTip('')
        names = dict(completed='扫描完成，已核对停止末态', cancelled='扫描已取消，已完成站点保留',
                     data_complete='所有站点原图已核对，本次未操作设备', failed='扫描未完成',
                     stop_unverified='未能确认停止末态', recording_failed='原图已提交，任务记录写入失败')
        text = f"{names.get(result['status'], result['status'])} · 已保存 {len(records)}/{result['total']} 站"
        details = [result.get('error'), *result.get('cleanup_errors', []), result.get('recording_error')]
        self.status.setText(text + ''.join('\n' + item for item in details if item))
        self.message.emit('success' if result['status'] in ('completed', 'data_complete') else 'warning', self.status.text())

    def fail(self, error):
        if self.worker is not None and self.worker.storage_remaining is not None:
            self.storage_label.setText('可用空间查询失败，请检查保存目录与磁盘连接后重试。')
        elif self.worker is not None and self.job is not None and (self.worker.path is None or self.worker.job is not None
                or Path(self.worker.path).resolve() == self.job.directory / 'scan_job.json'):
            self.records_current = False
            self.pending_manifest = None
            self.verification_label.setText('本次未核对通过，保留上次列表；未转到重建。请核对文件后重试。')
            self.show_records()
            self.storage_label.setText(self.storage_estimate() + '\n站点数量待重新核对，可用空间需重新查询。')
        self.status.setText(error)
        self.message.emit('error', '扫描任务 · ' + error)

    def finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.progress.finish()
        self.refresh()
        self.busy_changed.emit()
        manifest, self.pending_manifest = self.pending_manifest, None
        if manifest and not self.closing and not worker.cancel_event.is_set(): self.use_manifest.emit(manifest)
        elif manifest: self.verification_label.setText('已取消转到重建；当前站点列表保留。')

    def set_closing(self):
        self.closing = True
        self.progress.request_cancel()
        self.refresh()

    def open_folder(self):
        if self.job:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.job.directory)))

    def show_history(self):
        if self.worker is not None or self.closing or not self.history:
            return
        from .scan_history_dialog import ScanHistoryDialog
        dialog = ScanHistoryDialog(self.history, self, job=self.job)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def send_to_reconstruction(self):
        if self.job and self.records: self.review_current(handoff=True)

    def review_current(self, checked=False, *, handoff=False):
        if self.job is None or self.worker is not None or self.closing: return
        self.verification_label.setText('正在后台核对任务、清单与原图…' + ('通过后转到重建。' if handoff else ''))
        self.launch(ScanWorker(source='demo' if self.demo else 'hardware',
            path=self.job.directory / 'scan_job.json', job=self.job, handoff=handoff, parent=self))
