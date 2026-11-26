"""Explicit new-window launch using a checked data root; current writers stay put."""
import subprocess
from pathlib import Path
from threading import Event
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout
from luma_runtime import launch_command
from .data_directory import inspect_data_directory
from .storage_capacity import format_bytes
from .task_control import TaskCancelled
from .task_progress import TaskProgress


class DirectoryCheckWorker(QThread):
    checked = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, value, parent):
        super().__init__(parent); self.value = value; self.cancel_event = Event()

    def run(self):
        try: result = inspect_data_directory(self.value, self.cancel_event)
        except TaskCancelled: self.cancelled.emit()
        except Exception as exc: self.failed.emit(str(exc) or type(exc).__name__)
        else: self.checked.emit(result)


class DataDirectoryDialog(QDialog):
    def __init__(self, current_root, demo, theme, parent=None):
        super().__init__(parent)
        self.current_root = Path(current_root).resolve()
        self.demo, self.theme = demo, theme
        self.worker = self.checked = None
        self.generation = 0
        self.pending_done = None
        self.launched = False
        self.setWindowTitle('在其他数据目录打开工作台'); self.resize(780, 580); self.setMinimumSize(640, 490)
        layout = QVBoxLayout(self)
        info = QLabel('新窗口使用所选目录保存原图、结果和配置。当前窗口继续使用原目录，已有数据不搬移。'
                      '\n新目录不自动继承当前转台验收；新窗口按所选目录已有配置检查。')
        info.setWordWrap(True); layout.addWidget(info)
        current = QLineEdit(str(self.current_root)); current.setReadOnly(True)
        current.setAccessibleName('当前数据目录'); current.setToolTip(str(self.current_root))
        layout.addWidget(QLabel('当前窗口数据目录')); layout.addWidget(current)
        layout.addWidget(QLabel('目标数据目录'))
        row = QHBoxLayout(); self.path = QLineEdit(); self.path.setPlaceholderText('选择已有目录，或输入待创建目录的绝对路径')
        self.path.setAccessibleName('目标数据目录'); row.addWidget(self.path, 1)
        self.choose_button = QPushButton('选择…'); self.choose_button.clicked.connect(self.choose); row.addWidget(self.choose_button)
        layout.addLayout(row)
        mode = QLabel('新窗口模式：' + ('演示（不访问硬件）' if demo else '硬件（不自动连接设备）'))
        layout.addWidget(mode)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setPlaceholderText('检查后显示实际保存路径与可用空间。只读检查不创建目录、不验证写权限。')
        layout.addWidget(self.details, 1)
        self.status = QLabel('选择目录后先检查；新窗口启动时才创建必要目录并验证写权限。')
        self.status.setWordWrap(True); self.status.setTextFormat(Qt.PlainText)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse); layout.addWidget(self.status)
        self.progress = TaskProgress(); layout.addWidget(self.progress)
        actions = QHBoxLayout()
        self.check_button = QPushButton('检查目录'); self.check_button.clicked.connect(self.check)
        self.launch_button = QPushButton('在此目录打开新窗口'); self.launch_button.setObjectName('primary')
        self.launch_button.clicked.connect(self.launch)
        close = QPushButton('关闭'); close.clicked.connect(self.reject)
        for button in (self.check_button, self.launch_button, close): actions.addWidget(button)
        layout.addLayout(actions); self.path.textChanged.connect(self.invalidate); self.refresh()

    def refresh(self):
        idle = self.worker is None and self.pending_done is None
        self.choose_button.setEnabled(idle)
        self.check_button.setEnabled(idle and bool(self.path.text().strip()))
        self.launch_button.setEnabled(idle and self.checked is not None and not self.launched)

    def invalidate(self):
        self.generation += 1; self.checked = None; self.launched = False; self.details.clear()
        if self.worker is not None: self.worker.cancel_event.set()
        self.status.setText('目标目录已改变，请重新检查。'); self.refresh()

    def choose(self):
        selected = QFileDialog.getExistingDirectory(self, '选择数据目录', str(self.current_root.parent))
        if selected: self.path.setText(selected)

    def check(self):
        if self.worker is not None or self.pending_done is not None: return
        self.checked = None; self.launched = False; self.details.clear()
        generation = self.generation
        self.worker = worker = DirectoryCheckWorker(self.path.text(), self)
        worker.checked.connect(lambda result: self.show_checked(generation, result))
        worker.failed.connect(lambda error: self.show_error(generation, '目录检查失败：' + error))
        worker.cancelled.connect(lambda: self.show_error(generation, '目录检查已取消，未创建或移动数据。'))
        worker.finished.connect(self.finished)
        self.progress.start(worker.cancel_event); self.progress.update_progress(0, 0, '检查目录结构与磁盘空间')
        self.status.setText('正在只读检查…'); self.refresh(); worker.start()

    def show_checked(self, generation, result):
        if generation != self.generation or self.pending_done is not None: return
        if self.worker.cancel_event.is_set():
            self.show_error(generation, '目录检查已取消，未启动新窗口。'); return
        if Path(result['root']) == self.current_root:
            self.show_error(generation, '目标就是当前数据目录，请选择其他目录。'); return
        self.checked = result
        capacity = result['capacity']
        lines = ['目标：' + result['root'], '状态：' + ('已有目录' if result['exists'] else '新窗口启动时创建'),
                 '工作台原图：' + result['locations']['captures'], '标定结果：' + result['locations']['calibration'],
                 '点云结果：' + result['locations']['reconstruction'], '恢复记录：' + result['locations']['recovery'],
                 '配置：' + result['locations']['configs'], '可用空间：' + format_bytes(capacity['free_bytes']),
                 '查询位置：' + capacity['checked_directory'], '查询 UTC：' + capacity['checked_utc'],
                 '仅为空间快照；未预留空间、未验证写权限，也未验证已有配置是否适合当前设备。']
        self.details.setPlainText('\n'.join(lines))
        self.status.setText('目录结构与空间查询完成。确认路径后可打开新窗口；不会改变当前启动器的默认目录。')

    def show_error(self, generation, error):
        if generation != self.generation or self.pending_done is not None: return
        self.checked = None; self.status.setText(error)

    def finished(self):
        worker, self.worker = self.worker, None; worker.deleteLater(); self.progress.finish()
        if worker.cancel_event.is_set() and self.checked is not None:
            self.checked = None; self.status.setText('目录检查已取消，未启动新窗口。')
        if self.pending_done is not None: super().done(self.pending_done)
        else: self.refresh()

    def launch(self):
        if not self.launch_button.isEnabled(): return
        root = self.checked['root']
        try:
            process = subprocess.Popen(launch_command(self.demo, self.theme, root), cwd=str(self.current_root),
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (OSError, ValueError) as exc:
            self.status.setText('未能发起新窗口：' + str(exc)); return
        self.launched = True
        self.status.setText(f'已发送启动请求（进程 {process.pid}）。请在新窗口核对数据目录；启动期间的写权限或配置错误会由新窗口报告。')
        self.refresh()

    def done(self, result):
        if self.pending_done is not None: return
        self.pending_done = result
        if self.worker is not None:
            self.worker.cancel_event.set(); self.setEnabled(False)
        else: super().done(result)

    def closeEvent(self, event):
        if self.worker is not None: event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)
