"""Shared calibration workflow UI; operations use the same service as MCP."""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QDialog,
                             QDialogButtonBox, QSpinBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                             QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                             QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from .core import ROOT
from .widgets import Card


STATUS = {'pending': '待执行', 'ready': '就绪', 'running': '进行中', 'queued': '排队中',
          'completed': '已完成', 'succeeded': '已完成', 'failed': '失败', 'cancelled': '已取消',
          'cancelling': '正在取消', 'cancel_requested': '正在取消', 'not_started': '待执行',
          'attached': '已关联报告', 'result_attached_unreviewed': '报告待核验',
          'blocked': '条件不足', 'manual': '由现有页面完成'}
ACTIVE = {'queued', 'running', 'cancelling', 'cancel_requested', 'starting'}
FIELD_LABELS = {
    'manifest': '采集清单', 'manifest_path': '采集清单', 'intrinsics': '相机内参',
    'intrinsics_path': '相机内参', 'pairing_path': '图像配对文件', 'pairing': '图像配对文件',
    'geometry_path': '旋转几何文件', 'square_mm': '方格边长（mm）', 'columns': '内角点列数',
    'rows': '内角点行数', 'report_path': '报告文件', 'capture_report': '采集报告',
    'operator_confirmed': '已核对本次静态场景', 'operator_statement': '现场说明',
    'dataset': '数据集', 'name': '名称', 'output': '输出目录', 'output_root': '输出目录',
    'scene_ready': '标定板已固定且两路激光常亮', 'result_path': '结果文件',
    'station_reports': '转停拍采集报告', 'capture_path': '轴线采集报告',
    'capture_report_path': '静态采集报告', 'request_path': '本次采集请求文件',
    'exclude_laser_corners_px': '光线附近角点排除距离（px）',
    'accepted_stations_only': '只使用采集检查通过的站点',
}
STEP_NOTES = {
    'intrinsics': '使用关光转停拍报告求解相机内参。当前适配 11×8 内角点、10 mm 方格；查看覆盖和留出误差后决定是否偶尔调整板位置或俯仰。',
    'laser_planes': '相机和两路激光保持不动，两路常亮。合并不同深度与朝向的采集报告，内参固定；两路光平面分别拟合并保存为候选。',
    'rotation_axis': '关闭激光，以固定在转台上的棋盘求解轴线与编码器比例。编码器反馈不等同于独立实测台面角度；仍需另组板位姿验证。',
    'board_probe': '仅拍静态标定板检查图（8000 µs），不连接转台。整板和两路激光可见、板已固定且转台静止后，再勾选本次现场确认。',
    'exposure_sweep': '固定标定板、相机与两路常亮激光，自动拍摄固定曝光阶梯并恢复相机设置。用于检查中心位置随曝光的变化；不转动转台。',
    'board_quality_analysis': '读取静态检查或曝光阶梯原图，分析平面残差、重复稳定性、中心随曝光漂移及条件三维不确定度。不会修改标定。',
    'profile_quality': '回放已有纸杯与量块数据，对比旧版和新版测量质量、错层与起伏；使用固定实验输入，原图与现用标定保持不变。',
    'restricted_joint': '使用冻结的现有数据运行受限联合候选：固定相机内参和轴线，只调整两路光平面。输出对照报告，不自动启用候选。',
    'independent_validation': '关联另组位姿或标准件验证报告；关联只记录文件与哈希，不自动认定通过，也不替代独立尺寸检验。',
    'automatic_capture': '导入已填写现场条件的本次采集请求。复用受保护转停拍：先检查、单向分段转动、核对停稳、再拍摄。姿态不足时才提示调整棋盘；不提供连续扫描。',
}


class DeviceLeaseCoordinator:
    """Both GUI device threads share one cross-process lease until both close."""
    def __init__(self, service):
        self.service = service
        self.owner = 'workbench_' + uuid4().hex
        self.resources = set()
        self.lock = threading.RLock()

    def acquire(self, resource):
        with self.lock:
            if resource in self.resources:
                return
            if not self.resources:
                self.service.claim_devices(self.owner)
            self.resources.add(resource)

    def release(self, resource):
        with self.lock:
            if resource not in self.resources:
                return
            self.resources.discard(resource)
            if not self.resources:
                self.service.release_devices(self.owner)


class MotionRequestDialog(QDialog):
    """Prepare a single-use request; saving never connects or moves hardware."""
    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root=Path(root);self.request_path=None
        self.setWindowTitle('填写本次转停拍条件');self.resize(620,580)
        box=QVBoxLayout(self)
        note=QLabel('为当前固定方式和行程登记本次条件。保存仅生成请求文件，不启动设备。改变板位置、激光状态或行程后，请重新登记。')
        note.setWordWrap(True);box.addWidget(note)
        form=QFormLayout();box.addLayout(form)
        self.mode=QComboBox()
        for title,value in [('相机内参（关光）','intrinsics'),('两路光平面（常亮）','laser'),('旋转轴（关光）','axis')]:self.mode.addItem(title,value)
        self.direction=QComboBox();self.direction.addItem('正向','forward');self.direction.addItem('反向','reverse')
        self.stations=QSpinBox();self.stations.setRange(1,11);self.stations.setValue(3)
        self.lasers=QComboBox();self.lasers.addItem('请选择实际激光状态',None);self.lasers.addItem('两路均关闭','off');self.lasers.addItem('两路均常亮','both_on')
        for title,field in [('采集用途',self.mode),('本次方向',self.direction),('站数',self.stations),('实际激光状态',self.lasers)]:form.addRow(title,field)
        self.site={}
        for key,title in [('board_fixed','棋盘和夹具已可靠固定'),('travel_clear','本次方向及全部站点行程无障碍'),('operator_at_estop','我在急停旁'),('independent_link_loss_stop_available','独立失联停机可用'),('camera_lens_fixed','相机和镜头位置保持固定')]:
            field=QCheckBox(title);self.site[key]=field;box.addWidget(field)
        self.statement=QPlainTextEdit();self.statement.setPlaceholderText('写明对当前模式、方向、站数与行程的现场确认');self.statement.setMaximumHeight(85)
        box.addWidget(self.statement)
        self.error=QLabel('');self.error.setWordWrap(True);self.error.setTextFormat(Qt.PlainText);box.addWidget(self.error)
        buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText('保存本次请求（不启动）');buttons.button(QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.save_request);buttons.rejected.connect(self.reject);box.addWidget(buttons)
        self.mode.currentIndexChanged.connect(self.reset_confirmation)
        self.direction.currentIndexChanged.connect(self.reset_confirmation)
        self.stations.valueChanged.connect(self.reset_confirmation)
        self.lasers.currentIndexChanged.connect(self.reset_confirmation)

    def reset_confirmation(self,*_):
        for field in self.site.values():field.setChecked(False)
        self.error.setText('采集设置已变化，请按当前设置重新核对现场条件。')

    def save_request(self):
        from capture_calibration_workflow import validate_request
        request={'schema_version':1,'request_id':'gui_'+uuid4().hex,'mode':self.mode.currentData(),
                 'direction':self.direction.currentData(),'stations':self.stations.value(),'laser_state':self.lasers.currentData(),
                 'confirmed_utc':datetime.now(timezone.utc).isoformat(),'confirmation_text':self.statement.toPlainText().strip(),
                 'site':{key:field.isChecked() for key,field in self.site.items()}}
        if request['laser_state'] is None:self.error.setText('请选择实际激光状态。');return
        if not all(request['site'].values()):self.error.setText('当前现场条件尚未全部确认，请核对后再保存。');return
        if not request['confirmation_text']:self.error.setText('请填写当前行程的现场确认说明。');return
        try:
            validate_request(request)
            directory=self.root/'results'/'calibration_workflows'/'requests';directory.mkdir(parents=True,exist_ok=True)
            path=directory/(request['request_id']+'.json')
            with path.open('x',encoding='utf-8') as stream:json.dump(request,stream,ensure_ascii=False,indent=2)
        except Exception as exc:self.error.setText(str(exc));return
        self.request_path=path;self.accept()


class ServiceCall(QThread):
    result = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self):
        try:
            self.result.emit(self.function())
        except Exception as exc:
            self.failed.emit(str(exc))


class CalibrationWorkflowPage(QWidget):
    busy_changed = pyqtSignal()
    navigate_requested = pyqtSignal(int)

    def __init__(self, service, *, demo=False, device_state=None, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(650)
        self.service, self.demo = service, demo
        self.device_state = device_state or (lambda: {})
        self.worker = None
        self.closing = False
        self.plan = None
        self.steps = []
        self.fields = {}
        self.job = None
        self.selected_step = None
        self.last_validation = None
        self.output_path = ''
        self._refresh_after = False
        self._load_plan_after = False
        self._job_after = None
        self._cancel_pending = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 10, 8, 8)
        outer.setSpacing(12)

        header = Card('自动标定流程', '逐步采集、求解与验证。只在覆盖不足时调整标定板；新结果作为候选保存，不自动覆盖当前标定。')
        bar = QHBoxLayout()
        self.plan_name = QLineEdit('本次标定')
        self.plan_name.setAccessibleName('新流程名称')
        self.plan_name.setMaximumWidth(220)
        self.create_button = QPushButton('新建流程')
        self.create_button.clicked.connect(self.create_plan)
        self.plan_choice = QComboBox()
        self.plan_choice.setMinimumWidth(180)
        self.plan_choice.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.plan_choice.currentIndexChanged.connect(self.select_plan)
        self.refresh_button = QPushButton('刷新')
        self.refresh_button.clicked.connect(self.refresh)
        for w in (self.plan_name, self.create_button, self.plan_choice, self.refresh_button):
            bar.addWidget(w)
        header.box.addLayout(bar)
        self.summary = QLabel('正在读取可用流程…')
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        header.box.addWidget(self.summary)
        outer.addWidget(header)

        self.splitter = QSplitter(Qt.Horizontal)
        self.step_table = QTableWidget(0, 3)
        self.step_table.setHorizontalHeaderLabels(['步骤', '能力', '状态'])
        self.step_table.verticalHeader().hide()
        self.step_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.step_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.step_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.step_table.setWordWrap(True)
        self.step_table.setMinimumWidth(285)
        self.step_table.itemSelectionChanged.connect(self.select_step)
        self.splitter.addWidget(self.step_table)

        right = QWidget(); box = QVBoxLayout(right); box.setContentsMargins(8, 0, 0, 0)
        self.step_title = QLabel('选择步骤')
        self.step_title.setStyleSheet('font-size: 12pt; font-weight: 600;')
        self.step_title.setWordWrap(True)
        box.addWidget(self.step_title)
        self.step_note = QLabel('流程和 MCP 使用相同任务状态与检查规则。')
        self.step_note.setWordWrap(True); self.step_note.setTextFormat(Qt.PlainText)
        self.step_note.setMinimumHeight(55)
        self.step_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.step_note)
        self.form_widget = QWidget(); self.form = QFormLayout(self.form_widget)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.form_scroll = QScrollArea(); self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setWidget(self.form_widget)
        self.form_scroll.setMinimumHeight(90)
        box.addWidget(self.form_scroll, 1)
        actions = QHBoxLayout()
        self.validate_button = QPushButton('检查输入'); self.validate_button.clicked.connect(self.validate)
        self.start_button = QPushButton('执行本步'); self.start_button.setObjectName('primary'); self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton('取消任务'); self.cancel_button.clicked.connect(self.cancel)
        self.existing_button = QPushButton('打开现有标定页'); self.existing_button.clicked.connect(self.open_existing)
        for b in (self.validate_button, self.start_button, self.cancel_button, self.existing_button):actions.addWidget(b)
        box.addLayout(actions)
        self.job_status = QLabel('尚未启动任务。')
        self.job_status.setTextFormat(Qt.PlainText); self.job_status.setWordWrap(True)
        box.addWidget(self.job_status)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1000)
        self.log.setAccessibleName('流程任务日志'); self.log.setMinimumHeight(90)
        box.addWidget(self.log, 1)
        output = QHBoxLayout()
        self.result_path = QLineEdit(); self.result_path.setReadOnly(True)
        self.result_path.setPlaceholderText('任务完成后显示报告或输出目录')
        self.open_button = QPushButton('打开结果'); self.open_button.clicked.connect(self.open_result)
        self.attach_button = QPushButton('关联已有报告…'); self.attach_button.clicked.connect(self.attach_result)
        output.addWidget(self.result_path, 1); output.addWidget(self.open_button); output.addWidget(self.attach_button)
        box.addLayout(output)
        self.splitter.addWidget(right); self.splitter.setStretchFactor(1, 1); self.splitter.setSizes([335, 690])
        outer.addWidget(self.splitter, 1)
        footer = QLabel('相机内参采集可关光；光平面采集两路常亮。自动转停拍由已验证的运动入口执行；流程页不会放宽保护范围。')
        footer.setWordWrap(True); footer.setTextFormat(Qt.PlainText)
        outer.addWidget(footer)
        self.poll_timer = QTimer(self); self.poll_timer.setInterval(800); self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start()
        self.refresh_controls()
        QTimer.singleShot(0, self.refresh)

    def call(self, function, callback):
        if self.worker is not None:return False
        worker = ServiceCall(function, self); self.worker = worker
        worker.result.connect(callback); worker.failed.connect(self.show_error)
        worker.finished.connect(self.call_finished); self.refresh_controls(); worker.start(); return True

    def call_finished(self):
        old, self.worker = self.worker, None
        if old:old.deleteLater()
        self.refresh_controls(); self.busy_changed.emit()
        if self._cancel_pending:
            self._cancel_pending = False
            self.cancel()
        elif self._load_plan_after and not self.closing:
            self._load_plan_after = False
            QTimer.singleShot(0, self.select_plan)
        elif self._job_after and not self.closing:
            identity, self._job_after = self._job_after, None
            QTimer.singleShot(0, lambda: self.call(lambda: self.service.get_job(identity), self.show_job))

    def show_error(self, error):
        self.job_status.setText('未完成：' + str(error)); self.log.appendPlainText(str(error))

    def refresh(self):
        if self.worker is not None:return
        selected = self.plan_choice.currentData()
        self.call(lambda: (self.service.capabilities(), self.service.list_plans()), lambda value:self.loaded(value,selected))

    def loaded(self, value, selected):
        caps, plans = value
        self.steps = caps['steps']
        active = caps.get('active_jobs', [])
        if active:
            self.job=active[0]
            selected=self.job['plan_id']
            self._job_after=self.job['id']
        if isinstance(plans, dict):plans = plans.get('plans', [])
        if not selected and plans:selected=plans[0]['id']
        self.plan_choice.blockSignals(True); self.plan_choice.clear(); self.plan_choice.addItem('选择已有流程', None)
        for plan in plans:
            self.plan_choice.addItem(str(plan.get('name') or plan['id']),plan['id'])
        index = self.plan_choice.findData(selected)
        self.plan_choice.setCurrentIndex(max(index,0)); self.plan_choice.blockSignals(False)
        self.summary.setText(('演示模式：仅查看流程，不执行真实采集或求解。\n' if self.demo else '')
                             + '每步独立保留输入、日志与报告；只有验证通过的结果才可供后续步骤选用。')
        self.render_steps()
        if selected and index>=0:self._load_plan_after = True

    def create_plan(self):
        if self.demo or self.closing:return
        name = self.plan_name.text().strip()
        if not name:self.show_error('请填写流程名称。');return
        def created(plan):
            self.plan = plan; self.plan_choice.blockSignals(True)
            self.plan_choice.addItem(plan.get('name',name),plan['id']); self.plan_choice.setCurrentIndex(self.plan_choice.count()-1)
            self.plan_choice.blockSignals(False); self.render_steps(); self.job_status.setText('流程已建立。选择步骤并检查输入。')
        self.call(lambda:self.service.create_plan(name),created)

    def select_plan(self, *_):
        self.last_validation = None
        ident = self.plan_choice.currentData()
        if not ident:self.plan = None;self.render_steps();return
        if self.worker is not None:return
        def loaded(plan):
            self.plan=plan;self.render_steps();self.queue_selected_job()
        self.call(lambda:self.service.get_plan(ident),loaded)

    def render_steps(self):
        old_id = self.selected_step['id'] if self.selected_step else None
        self.step_table.blockSignals(True);self.step_table.setRowCount(len(self.steps))
        for i,step in enumerate(self.steps):
            state=(self.plan or {}).get('steps',{}).get(step['id'],{})
            status=state.get('status','pending') if isinstance(state,dict) else state
            kind=step.get('kind','offline')
            capability=('可执行' if step.get('available') else '待接入')
            if kind in ('manual','unsupported','external'):capability='关联报告'
            for j,text in enumerate((step.get('title',step['id']),capability,STATUS.get(status,str(status)))):
                item=QTableWidgetItem(str(text));item.setToolTip(str(text));self.step_table.setItem(i,j,item)
        self.step_table.setColumnWidth(0,170);self.step_table.setColumnWidth(1,70);self.step_table.setColumnWidth(2,80)
        self.step_table.resizeRowsToContents()
        row=next((i for i,s in enumerate(self.steps) if s['id']==old_id),0)
        if self.steps:self.step_table.selectRow(row)
        self.step_table.blockSignals(False);self.select_step()

    def select_step(self):
        row=self.step_table.currentRow()
        if not 0<=row<len(self.steps):return
        step=self.steps[row]
        if self.selected_step and step['id']==self.selected_step['id']:
            self.refresh_controls();return
        self.selected_step=step;self.last_validation=None
        self.step_title.setText(step.get('title',step['id']))
        self.step_note.setText(STEP_NOTES.get(step['id'], step.get('description') or step.get('note') or '')
                               + ('\n当前不可执行：' + step['reason'] if step.get('reason') else ''))
        while self.form.rowCount():self.form.removeRow(0)
        self.fields={};schema=step.get('input_schema',{});required=schema.get('required',[])
        for name,spec in schema.get('properties',{}).items():
            kind=spec.get('type','string');label=spec.get('title') or FIELD_LABELS.get(name,name)
            if name in required:label+=' *'
            if 'enum' in spec:
                field=QComboBox()
                for value in spec['enum']:field.addItem(str(value),value)
                if 'default' in spec:field.setCurrentIndex(max(0,field.findData(spec['default'])))
                field.currentIndexChanged.connect(self.edited)
            elif kind=='boolean':
                field=QCheckBox('已确认' if name=='operator_confirmed' else spec.get('description') or label)
                # Scene confirmations are always new user input, never defaults.
                field.setChecked(False if ('confirm' in name or 'ready' in name) else bool(spec.get('default',False)))
                field.toggled.connect(self.edited)
            elif kind in ('integer','number'):
                field=QDoubleSpinBox();field.setDecimals(0 if kind=='integer' else 6)
                field.setRange(spec.get('minimum',-1e8),spec.get('maximum',1e8));field.setValue(spec.get('default',spec.get('minimum',0)))
                field.valueChanged.connect(self.edited)
            elif kind in ('array','object'):
                field=QPlainTextEdit();field.setMaximumHeight(90)
                field.setPlaceholderText(json.dumps(spec.get('examples',[[] if kind=='array' else {}])[0],ensure_ascii=False))
                if 'default' in spec:field.setPlainText(json.dumps(spec['default'],ensure_ascii=False))
                field.textChanged.connect(self.edited)
            else:
                field=QLineEdit(str(spec.get('default','')));field.setPlaceholderText(spec.get('description',''))
                if name=='operator_statement':field.setPlaceholderText('说明板已固定、转台静止、两路激光常亮且相机与光路未移动')
                field.textChanged.connect(self.edited)
            field.setAccessibleName(label);field.setToolTip(spec.get('description',label));self.fields[name]=(field,spec)
            if kind == 'array' and spec.get('items',{}).get('type') == 'string':
                panel=QWidget();line=QVBoxLayout(panel);line.setContentsMargins(0,0,0,0);line.addWidget(field)
                choose=QPushButton('选择一个或多个采集报告…');choose.clicked.connect(lambda _,f=field:self.choose_reports(f));line.addWidget(choose)
                self.form.addRow(label,panel)
            elif isinstance(field,QLineEdit) and (any(k in name for k in ('path','manifest','intrinsics','geometry','report','pairing'))):
                panel=QWidget();line=QHBoxLayout(panel);line.setContentsMargins(0,0,0,0);line.addWidget(field,1)
                choose=QPushButton('选择…');choose.clicked.connect(lambda _,f=field,n=name:self.choose_input(f,n));line.addWidget(choose)
                if name=='request_path':
                    prepare=QPushButton('填写本次条件…');prepare.setEnabled(not self.demo)
                    prepare.clicked.connect(lambda _,f=field:self.prepare_motion_request(f));line.addWidget(prepare)
                self.form.addRow(label,panel)
            else:self.form.addRow(label,field)
        if not self.fields:self.form.addRow(QLabel('本步使用已登记的数据与固定设置。'))
        self.refresh_controls()
        self.queue_selected_job()

    def queue_selected_job(self):
        state=(self.plan or {}).get('steps',{}).get((self.selected_step or {}).get('id'),{})
        identity=state.get('job_id') if isinstance(state,dict) else None
        if identity and (not self.job or self.job.get('id') != identity):
            if self.worker is not None:self._job_after=identity
            else:self.call(lambda:self.service.get_job(identity),self.show_job)
        elif not identity and not (self.job and self.job.get('status') in ACTIVE):
            self.job=None;self.output_path='';self.result_path.clear();self.log.clear();self.job_status.setText('本步骤尚未运行任务。')
            reports=state.get('reports',[]) if isinstance(state,dict) else []
            if reports:
                self.output_path=str(reports[-1]['path']);self.result_path.setText(self.output_path)
                self.log.setPlainText('\n\n'.join('已关联：'+str(r['path'])+'\nSHA256：'+str(r.get('sha256','')) for r in reports))
                self.job_status.setText('已有报告已关联，内容待核验；现用标定未改变。')
            self.refresh_controls()

    def choose_reports(self,field):
        paths,_=QFileDialog.getOpenFileNames(self,'选择采集报告',str(ROOT/'captures'),'JSON 报告 (*.json)')
        if paths:field.setPlainText(json.dumps(paths,ensure_ascii=False,indent=2))

    def prepare_motion_request(self,field):
        if self.demo or self.closing:return
        dialog=MotionRequestDialog(self.service.root,self)
        if dialog.exec_()==QDialog.Accepted and dialog.request_path:field.setText(str(dialog.request_path))

    def choose_input(self,field,name):
        current=field.text().strip();path,_=QFileDialog.getOpenFileName(self,'选择'+FIELD_LABELS.get(name,name),str(Path(current).parent) if current else str(ROOT),'JSON 文件 (*.json);;所有文件 (*)')
        if path:field.setText(path)

    def edited(self,*_):self.last_validation=None;self.refresh_controls()

    def values(self):
        values={};required=self.selected_step.get('input_schema',{}).get('required',[])
        for name,(field,spec) in self.fields.items():
            if isinstance(field,QComboBox):value=field.currentData()
            elif isinstance(field,QCheckBox):value=field.isChecked()
            elif isinstance(field,QDoubleSpinBox):value=int(field.value()) if spec.get('type')=='integer' else field.value()
            elif isinstance(field,QPlainTextEdit):
                text=field.toPlainText().strip()
                if not text and name not in required:continue
                try:value=json.loads(text)
                except ValueError as exc:raise ValueError(FIELD_LABELS.get(name,name)+' 需要有效 JSON') from exc
            else:
                value=field.text().strip()
                if not value and name not in required:continue
            values[name]=value
        return values

    def validate(self):
        if not self.plan or not self.selected_step:return
        try:values=self.values()
        except ValueError as exc:self.show_error(exc);return
        step=self.selected_step['id'];plan=self.plan['id']
        def done(result):
            self.last_validation=(plan,step,values,result)
            self.job_status.setText('输入检查通过。' if result['valid'] else '输入检查未通过。')
            self.log.setPlainText('\n'.join(map(str,result.get('errors',[]))) or '输入、数据来源和本步条件检查通过；尚未启动。')
            self.refresh_controls()
        self.call(lambda:self.service.validate_step(plan,step,values),done)

    def start(self):
        if not self.start_button.isEnabled() or self.demo or self.closing:return
        try:values=self.values()
        except ValueError as exc:self.show_error(exc);return
        step=self.selected_step;state=self.device_state()
        if step.get('kind') in ('hardware','capture','camera','motion') and (state.get('camera_connected') or state.get('stage_connected')):
            self.show_error('采集任务需要独占设备，请先在设备工作台断开相机和转台。');return
        plan_id=self.plan['id']
        self.call(lambda:self.service.start_step(plan_id,step['id'],values),self.show_job)

    def show_job(self,job):
        was_active = bool(self.job and self.job.get('status') in ACTIVE)
        self.job=job;status=job.get('status','unknown')
        if was_active and status not in ACTIVE:self._load_plan_after = True
        self.job_status.setText(f"任务 {job['id']} · {STATUS.get(status,status)}")
        logs=job.get('log_tail','')
        if isinstance(logs,list):logs='\n'.join(map(str,logs))
        self.log.setPlainText(str(logs or job.get('error') or '任务已登记，等待输出。'))
        path=job.get('result_path') or ''
        if not path and isinstance(job.get('outputs'),list) and job['outputs']:
            first=job['outputs'][0];path=first.get('path','') if isinstance(first,dict) else first
        self.output_path=str(path);self.result_path.setText(self.output_path);self.result_path.setCursorPosition(0)
        self.refresh_controls();self.busy_changed.emit()

    def poll(self):
        if self.worker is not None:return
        if self.job and self.job.get('status') in ACTIVE:
            self.call(lambda:self.service.get_job(self.job['id']),self.show_job)

    def cancel(self):
        if not self.job or self.job.get('status') not in ACTIVE:return
        if self.worker is not None:
            self._cancel_pending=True
            return
        self.call(lambda:self.service.cancel_job(self.job['id']),self.show_job)

    def request_cancel(self):
        # A stop can arrive while start_step is still returning the new job ID.
        if self.worker is not None:self._cancel_pending=True;return True
        if self.job and self.job.get('status') in ACTIVE:self.cancel();return True
        return False

    def hardware_running(self):
        return bool(self.job and self.job.get('status') in ACTIVE and self.job.get('kind') in ('camera','motion','hardware','capture'))

    def attach_result(self):
        if not self.plan or not self.selected_step or self.demo:return
        path,_=QFileDialog.getOpenFileName(self,'关联本步骤已有报告',str(ROOT/'results'),'JSON 报告 (*.json)')
        if not path:return
        plan_id,step_id=self.plan['id'],self.selected_step['id']
        def done(plan):self.plan=plan;self.render_steps();self.job_status.setText('报告已关联并记录哈希，内容待核验；未覆盖当前标定。')
        self.call(lambda:self.service.attach_result(plan_id,step_id,path),done)

    def open_existing(self):
        ident=self.selected_step['id'] if self.selected_step else ''
        index=2 if 'axis' in ident else 1 if 'laser' in ident or 'plane' in ident else 0
        self.navigate_requested.emit(index)

    def open_result(self):
        if self.output_path and Path(self.output_path).exists():QDesktopServices.openUrl(QUrl.fromLocalFile(self.output_path))

    def refresh_controls(self):
        if not hasattr(self,'start_button'):return
        running=bool(self.job and self.job.get('status') in ACTIVE);busy=self.worker is not None or running or self.closing
        selected=bool(self.plan and self.selected_step);available=bool(self.selected_step and self.selected_step.get('available'))
        self.create_button.setEnabled(not busy and not self.demo);self.plan_name.setEnabled(not busy and not self.demo)
        self.plan_choice.setEnabled(not busy);self.refresh_button.setEnabled(not busy)
        self.step_table.setEnabled(not busy);self.form_widget.setEnabled(not busy)
        self.validate_button.setEnabled(selected and not busy)
        valid=bool(self.last_validation and self.last_validation[3].get('valid'))
        self.start_button.setEnabled(selected and available and valid and not busy and not self.demo)
        self.cancel_button.setEnabled(running and self.worker is None and self.job.get('status') not in ('cancelling','cancel_requested'))
        self.open_button.setEnabled(bool(self.output_path and Path(self.output_path).exists()))
        self.attach_button.setEnabled(selected and not busy and not self.demo)
        self.existing_button.setEnabled(bool(self.selected_step) and not busy)

    def is_running(self):return self.worker is not None or bool(self.job and self.job.get('status') in ACTIVE)

    def set_closing(self):
        self.closing=True;self.refresh_controls()
        self.request_cancel()
