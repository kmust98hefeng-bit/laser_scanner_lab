"""Sortable frozen calibration results with explicit units and source identity."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHeaderView, QLabel, QLineEdit,
                             QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)


def raw_stripe_summary(data):
    text = (f'单张开光原图检出 {data["raw_points"]} 点 · '
            f'与差分靶上条纹共有 {data["common_profiles"]}/{data["difference_on_board_points"]} 个剖面')
    if data['common_profiles']:
        text += f' · 条纹中心偏差 RMS {data["lateral_rms_px"]:.3f} px，最大 {data["lateral_max_px"]:.3f} px'
    return text


class CalibrationReportDialog(QDialog):
    def __init__(self, review, parent=None):
        super().__init__(parent)
        report, rows, kind = review['report'], review['rows'], review['kind']
        self.rows = rows
        self.setWindowTitle('光平面标定结果' if kind == 'laser' else '旋转轴标定结果')
        self.resize(1080, 760); self.setMinimumSize(900, 650)
        layout = QVBoxLayout(self)
        vector = lambda values: ', '.join(f'{v:.8g}' for v in values)
        lines = [('演示数据' if report['source'] == 'demo' else '实机采集记录')
                 + f' · 相机 {report.get("camera_serial") or "未记录"} · {report["image_size"][0]} × {report["image_size"][1]}',
                 '坐标系：OpenCV 相机坐标系 · 长度 mm · 角度 °']
        if kind == 'laser':
            lines.append('平面 [nx, ny, nz, d]：' + vector(report['laser_plane']['coefficients']))
            for role, name in (('train', '求解'), ('holdout', '留出')):
                data = report[role]
                lines.append(f'{name} {data["pair_count"]} 对 · 点到平面 RMS {data["rms_mm"]:.6g} mm · 最大绝对残差 {data["max_abs_mm"]:.6g} mm')
            columns = [('用途', 'role'), ('关光帧', 'off_frame_id'), ('开光帧', 'on_frame_id'),
                       ('点数', 'point_count'), ('RMS / mm', 'rms_mm'), ('最大 / mm', 'max_abs_mm'),
                       ('靶标 RMS / px', 'board_reprojection_rms_px')]
            if 'pair_corner_limits_px' in report:
                limits = report['pair_corner_limits_px']
                lines.append(f'开关光角点偏差上限 · RMS {limits["rms"]:g} px · 最大 {limits["maximum"]:g} px')
                columns.extend([('配对 RMS / px', 'pair_corner_rms_px'), ('配对最大 / px', 'pair_corner_max_px')])
        else:
            lines.extend(['轴上点：' + vector(report['point_camera_mm']), '轴正方向：' + vector(report['axis_camera']),
                          f'参考角度 {report["reference_deg"]:.8g}° · 位置求解条件数 {report["position_condition_number"]:.6g}（越大越敏感）'])
            lines.append('角度测量来源：' + str(report.get('measurement_note') or '未记录'))
            columns = [('用途', 'role'), ('帧标识', 'frame_id'), ('实测角度 / °', 'angle_deg'),
                       ('位置残差 / mm', 'translation_error_mm'), ('角度残差 / °', 'rotation_error_deg'),
                       ('重投影 RMS / px', 'reprojection_rms_px')]
        lines.append('以下为报告原有统计；不重新拟合、改变分组或据此宣称独立三维精度。')
        summary = QLabel('\n'.join(lines)); summary.setWordWrap(True); summary.setTextFormat(Qt.PlainText)
        summary.setTextInteractionFlags(Qt.TextSelectableByMouse); layout.addWidget(summary)
        source = QLineEdit(report['result_path']); source.setReadOnly(True); source.setCursorPosition(0)
        source.setToolTip('SHA256: ' + review['sha256']); layout.addWidget(source)
        self.filter = QComboBox(); self.filter.addItems(('全部记录', '求解', '留出'))
        layout.addWidget(self.filter)
        self.table = QTableWidget(len(rows), len(columns)); self.table.setHorizontalHeaderLabels([v[0] for v in columns])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True); self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for index, row in enumerate(rows):
            for column, (_, key) in enumerate(columns):
                value = {'train': '求解', 'holdout': '留出'}[row[key]] if key == 'role' else row[key]
                item = QTableWidgetItem(); item.setData(Qt.DisplayRole, value); item.setData(Qt.UserRole, index)
                item.setToolTip(str(value)); self.table.setItem(index, column, item)
        for column, (_, key) in enumerate(columns):
            self.table.setColumnWidth(column, 65 if key == 'role' else 110 if 'frame_id' in key else 145)
        self.table.setSortingEnabled(True)
        self.table.sortItems(4 if kind == 'laser' else 3, Qt.DescendingOrder)
        layout.addWidget(self.table, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(130)
        layout.addWidget(self.details)
        self.table.itemSelectionChanged.connect(self.select_row)
        self.filter.currentIndexChanged.connect(self.filter_rows)
        self.inputs_text = '\n'.join(f'{name}: {item["path"]}\nSHA256: {item["sha256"]}' for name, item in report['inputs'].items())
        close = QPushButton('关闭'); close.clicked.connect(self.accept); layout.addWidget(close, alignment=Qt.AlignRight)
        self.filter_rows()

    def select_row(self):
        index = self.table.currentRow()
        if index < 0 or self.table.isRowHidden(index):
            self.details.clear(); return
        row = self.rows[self.table.item(index, 0).data(Qt.UserRole)]
        text = '\n'.join(f'{key}: {value}' for key, value in row.items() if key.endswith(('frame_id', 'sha256')))
        if 'matched_camera_readback' in row:
            settings = row['matched_camera_readback']
            exposure, gain = settings.get('ExposureTime'), settings.get('Gain')
            text += '\n两帧相机读回一致的参数 · 曝光 ' + (f'{exposure:g} μs' if exposure is not None else '记录不足')
            text += ' · 增益 ' + (f'{gain:g} dB' if gain is not None else '记录不足')
        if 'raw_stripe_comparison' in row:
            text += '\n' + raw_stripe_summary(row['raw_stripe_comparison'])
        self.details.setPlainText(text + '\n\n报告引用的输入（此处未重验原图）：\n' + self.inputs_text)

    def filter_rows(self):
        first = None
        for index in range(self.table.rowCount()):
            row = self.rows[self.table.item(index, 0).data(Qt.UserRole)]
            visible = self.filter.currentIndex() == 0 or row['role'] == ('train' if self.filter.currentIndex() == 1 else 'holdout')
            self.table.setRowHidden(index, not visible)
            if visible and first is None: first = index
        self.table.clearSelection(); self.details.clear()
        if first is not None: self.table.selectRow(first)
