"""Read-only station preview; planned angles are never feedback evidence."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView,
                             QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout)
from .scan_draft import draft_angles


class ScanPlanDialog(QDialog):
    def __init__(self, draft, parent=None):
        super().__init__(parent)
        self.setWindowTitle('扫描计划 · 站点预览')
        self.resize(720, 560)
        angles = draft_angles(draft)
        layout = QVBoxLayout(self)
        label = QLabel(f'{len(angles):,} 站 · 起点 {angles[0]:.3f}° → 终点 {angles[-1]:.3f}°\n'
                       f'站间累计行程 {abs(angles[-1] - angles[0]):.3f}° · 每站连续停稳 {draft["settle_s"]:.3f} s\n'
                       '角度为计划给定值；不表示已到位或台面实测角度。首站从当前位置的行程尚未确定。')
        label.setWordWrap(True); label.setTextFormat(Qt.PlainText)
        layout.addWidget(label)
        self.table = QTableWidget(len(angles), 3)
        self.table.setHorizontalHeaderLabels(['站点', '目标台面角度（°）', '相对上一站（°）'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide(); self.table.setAlternatingRowColors(True)
        for row, angle in enumerate(angles):
            for col, text in enumerate((str(row + 1), f'{angle:.3f}',
                                        '由当前位置决定' if row == 0 else f'{angle - angles[row - 1]:+.3f}')):
                self.table.setItem(row, col, QTableWidgetItem(text))
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText('关闭')
        buttons.rejected.connect(self.reject); layout.addWidget(buttons)
