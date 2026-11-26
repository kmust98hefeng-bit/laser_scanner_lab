"""Review the latest import outcome without changing files or dataset membership."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QApplication)

STATUS_NAMES = dict(added='已加入', duplicate='重复跳过', rejected='未通过', withheld='未提交')


class ImportReviewDialog(QDialog):
    def __init__(self, rows, parent=None):
        super().__init__(parent)
        self.rows = [dict(row) for row in rows]
        self.setWindowTitle('最近一次导入明细'); self.resize(1080, 720); self.setMinimumSize(820, 560)
        if parent:
            self.setPalette(parent.window().palette()); self.setStyleSheet(parent.window().styleSheet())
        layout = QVBoxLayout(self)
        note = QLabel('记录本次导入时的处理结果；后续移出或撤销不会改写此记录。原图保留，未记录身份的外部图像不会绑定当前相机。')
        note.setWordWrap(True); note.setTextFormat(Qt.PlainText); layout.addWidget(note)
        filters = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索路径、相机或原因')
        self.status_filter = QComboBox(); self.status_filter.addItem('全部结果', None)
        for key, title in STATUS_NAMES.items(): self.status_filter.addItem(title, key)
        filters.addWidget(self.search, 1); filters.addWidget(self.status_filter); layout.addLayout(filters)
        self.summary = QLabel(); layout.addWidget(self.summary)
        self.table = QTableWidget(len(rows), 5)
        self.table.setHorizontalHeaderLabels(['处理结果', '原图路径', '分辨率', '相机', '原因'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True); self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate((100, 330, 115, 125)): self.table.setColumnWidth(col, width)
        for index, row in enumerate(self.rows):
            values = [STATUS_NAMES[row['status']], row['path'], row.get('size', '—'),
                      row.get('serial') or '未记录', row.get('reason', '')]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value)); item.setToolTip(str(value)); self.table.setItem(index, column, item)
        layout.addWidget(self.table, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setPlaceholderText('选择一行查看完整路径和处理原因。')
        self.details.setMaximumHeight(110); layout.addWidget(self.details)
        self.table.itemSelectionChanged.connect(self.show_detail)
        actions = QHBoxLayout()
        self.copy_button = QPushButton('复制当前筛选明细'); self.copy_button.clicked.connect(self.copy_visible)
        close = QPushButton('关闭'); close.clicked.connect(self.accept)
        actions.addWidget(self.copy_button); actions.addStretch(); actions.addWidget(close); layout.addLayout(actions)
        self.search.textChanged.connect(self.refresh); self.status_filter.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        query, status = self.search.text().casefold(), self.status_filter.currentData()
        visible = 0
        for index, row in enumerate(self.rows):
            show = (status is None or row['status'] == status) and query in ' '.join(str(v) for v in row.values()).casefold()
            self.table.setRowHidden(index, not show); visible += show
        self.summary.setText(f'显示 {visible}/{len(self.rows)} 项 · ' + ' · '.join(
            f'{label} {sum(row["status"] == key for row in self.rows)}' for key, label in STATUS_NAMES.items()))
        self.copy_button.setEnabled(bool(visible))
        self.table.clearSelection(); self.details.clear()

    def show_detail(self):
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            self.details.clear(); return
        row = selected[0].row()
        self.details.setPlainText('原图：' + self.table.item(row, 1).text() + '\n处理结果：'
            + self.table.item(row, 0).text() + '\n原因：' + self.table.item(row, 4).text())

    def copy_visible(self):
        lines = ['处理结果\t原图路径\t分辨率\t相机\t原因']
        for row in range(self.table.rowCount()):
            if not self.table.isRowHidden(row):
                lines.append('\t'.join(self.table.item(row, col).text().replace('\t', ' ').replace('\n', ' ') for col in range(5)))
        QApplication.clipboard().setText('\n'.join(lines))
