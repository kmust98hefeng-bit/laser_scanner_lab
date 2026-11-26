"""Reusable dark-theme widgets; all overlays are display-only."""
import math
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QRectF, QPointF, QEvent, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QSizePolicy, QVBoxLayout, QWidget)
from .themes import colors_for, label_style

ACCENT = "#6ce2c3"


def text_label(text, size=10, color="#9aa9bb", bold=False):
    label = QLabel(text)
    if len(text) > 48:
        label.setWordWrap(True)
    label_style(label, f"color:{color}; font-size:{size}pt; font-weight:{600 if bold else 400};")
    return label


class Card(QFrame):
    def __init__(self, title=None, subtitle=None):
        super().__init__()
        self.setObjectName("card")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(20, 18, 20, 18)
        self.box.setSpacing(12)
        if title:
            self.box.addWidget(text_label(title, 12, "#edf4fc", True))
        if subtitle:
            label = text_label(subtitle, 9)
            label.setWordWrap(True)
            self.box.addWidget(label)


class WrappingCard(Card):
    """Honor wrapped-label height inside horizontal splitters and scroll areas."""
    def reflow(self):
        if hasattr(self, 'box') and not getattr(self, '_reflowing', False):
            self._reflowing = True
            try:
                height = max(self.box.minimumSize().height(), self.box.totalHeightForWidth(self.width()))
                if height != self.minimumHeight(): self.setMinimumHeight(height)
            finally:
                self._reflowing = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.LayoutRequest: self.reflow()
        return result


class PathPicker(QWidget):
    def __init__(self, label, placeholder, directory, filters, *, optional=False):
        super().__init__()
        self.label, self.directory, self.filters = label, directory, filters
        self.field = QLineEdit()
        self.field.setReadOnly(True)
        self.field.setPlaceholderText(placeholder)
        self.field.setToolTip(placeholder)
        self.field.setAccessibleName(label)
        self.button = QPushButton('选择文件')
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setAccessibleName('选择' + label)
        self.button.clicked.connect(self.browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.field, 1)
        layout.addWidget(self.button)
        if optional:
            clear = QPushButton('清除')
            clear.setCursor(Qt.PointingHandCursor)
            clear.setAccessibleName('清除' + label)
            clear.setEnabled(False)
            clear.clicked.connect(lambda: self.set_path(''))
            self.field.textChanged.connect(lambda text: clear.setEnabled(bool(text)))
            layout.addWidget(clear)

    def set_path(self, path):
        self.field.setText(str(path))
        self.field.setCursorPosition(0)
        self.field.setToolTip(str(path) or self.field.placeholderText())

    def browse(self):
        current = self.field.text()
        start = str(Path(current).parent) if current else str(self.directory)
        selected, _ = QFileDialog.getOpenFileName(self, '选择' + self.label, start, self.filters)
        if selected:
            self.set_path(selected)


class StatCard(Card):
    def __init__(self, title, value, unit, detail, accent=ACCENT):
        super().__init__()
        self.box.setContentsMargins(18, 14, 18, 13)
        self.box.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(text_label(title, 9))
        dot = text_label("●", 8, accent)
        top.addStretch()
        top.addWidget(dot)
        self.box.addLayout(top)
        line = QHBoxLayout()
        self.value = text_label(value, 23, "#f1f7ff", True)
        line.addWidget(self.value)
        line.addWidget(text_label(unit, 9))
        line.addStretch()
        self.box.addLayout(line)
        self.detail = text_label(detail, 8, "#7c8da3")
        self.box.addWidget(self.detail)


class PreviewCanvas(QFrame):
    roi_changed = pyqtSignal(object)
    pixel_changed = pyqtSignal(object)
    view_changed = pyqtSignal(float, bool)
    highlight_changed = pyqtSignal(int)

    def __init__(self, *, empty_text='连接相机，开始预览\n原始黑白图像将在这里显示'):
        super().__init__()
        self.empty_text = empty_text
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.gray = self.image = None
        self.highlight_mode = 0
        self.highlight_image = None
        self.image_rect = QRectF()
        self.crosshair = False
        self.grid = False
        self.roi_mode = False
        self.roi = None
        self.drag_origin = self.drag_end = None
        self.corners = []
        self.view_scale = None
        self.pan = QPointF()
        self.pan_origin = None
        self.hover_pos = None
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip('滚轮：以鼠标位置缩放；右键或中键拖动：平移；双击：适应窗口（非 ROI 模式）；Esc：取消正在框选的 ROI。')
        self.setObjectName("preview")

    def set_frame(self, gray):
        if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError('预览需要非空单通道 8 位原图')
        changed = self.gray is None or self.gray.shape != gray.shape
        self.gray = np.ascontiguousarray(gray).copy()
        contiguous = self.gray
        self.image = QImage(contiguous.data, contiguous.shape[1], contiguous.shape[0],
                            contiguous.strides[0], QImage.Format_Grayscale8).copy()
        self.highlight_image = None
        self.update_highlight_image()
        if changed:
            self.view_scale = None; self.pan = QPointF()
            self.drag_origin = self.drag_end = self.pan_origin = None
            self.corners = []
            if self.roi is not None: self.clear_roi()
            self.notify_view()
        self.update_geometry()
        self.update_pixel()
        self.update()

    def clear_frame(self):
        self.gray = self.image = None
        self.highlight_image = None
        self.image_rect = QRectF()
        self.roi = None
        self.drag_origin = self.drag_end = None
        self.corners = []
        self.view_scale = None; self.pan = QPointF(); self.pan_origin = self.hover_pos = None
        self.pixel_changed.emit(None); self.view_changed.emit(0., True)
        self.update()

    def set_highlight_mode(self, mode):
        if type(mode) is not int or mode not in (0, 1, 2, 3):
            raise ValueError('像素高亮模式无效')
        if mode == self.highlight_mode: return
        self.highlight_mode = mode
        self.update_highlight_image()
        self.highlight_changed.emit(mode)
        self.update()

    def update_highlight_image(self):
        if not self.highlight_mode or self.gray is None:
            self.highlight_image = None
            return
        if self.highlight_image is None:
            # One byte per pixel; a palette supplies transparent overlays without an RGBA mask.
            self.highlight_image = QImage(self.gray.data, self.gray.shape[1], self.gray.shape[0],
                self.gray.strides[0], QImage.Format_Indexed8).copy()
        palette = [QColor(0, 0, 0, 0).rgba()] * 256
        if self.highlight_mode in (1, 3): palette[255] = QColor(255, 62, 95, 210).rgba()
        if self.highlight_mode in (2, 3): palette[:5] = [QColor(50, 150, 255, 210).rgba()] * 5
        self.highlight_image.setColorTable(palette)

    def update_geometry(self):
        if self.image is None: return
        scale = self.view_scale if self.view_scale is not None else min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        self.image_rect = QRectF((self.width() - width) / 2 + self.pan.x(),
                                (self.height() - height) / 2 + self.pan.y(), width, height)

    def to_pixel(self, point, *, clamp=False):
        self.update_geometry()
        if self.image is None or (not clamp and not self.image_rect.contains(point)):
            return None
        x = (point.x() - self.image_rect.left()) / self.image_rect.width() * self.image.width()
        y = (point.y() - self.image_rect.top()) / self.image_rect.height() * self.image.height()
        return QPointF(min(max(0., x), self.image.width()), min(max(0., y), self.image.height()))

    def notify_view(self):
        self.update_geometry()
        scale = self.image_rect.width() / self.image.width() if self.image is not None else 0.
        self.view_changed.emit(scale * self.devicePixelRatioF() * 100, self.view_scale is None)

    def fit_view(self):
        self.view_scale = None; self.pan = QPointF(); self.pan_origin = None
        self.notify_view(); self.update_pixel(); self.update()

    def native_view(self):
        if self.image is None: return
        self.zoom_at(1. / self.devicePixelRatioF(), QPointF(self.width() / 2, self.height() / 2))

    def zoom_at(self, scale, anchor):
        if self.image is None: return
        self.update_geometry()
        relative = QPointF((anchor.x() - self.image_rect.left()) / self.image_rect.width() - .5,
                           (anchor.y() - self.image_rect.top()) / self.image_rect.height() - .5)
        self.view_scale = max(.01 / self.devicePixelRatioF(), min(64. / self.devicePixelRatioF(), scale))
        self.pan = QPointF(anchor.x() - self.width() / 2 - relative.x() * self.image.width() * self.view_scale,
                           anchor.y() - self.height() / 2 - relative.y() * self.image.height() * self.view_scale)
        self.constrain_pan(); self.notify_view(); self.update_pixel(); self.update()

    def constrain_pan(self):
        self.update_geometry()
        width, height = self.image_rect.width(), self.image_rect.height()
        dx = max(0., (self.width() + width) / 2 - min(32., width))
        dy = max(0., (self.height() + height) / 2 - min(32., height))
        self.pan = QPointF(max(-dx, min(dx, self.pan.x())), max(-dy, min(dy, self.pan.y())))

    def update_pixel(self):
        point = self.to_pixel(self.hover_pos) if self.hover_pos is not None else None
        if point is None or self.gray is None or point.x() >= self.gray.shape[1] or point.y() >= self.gray.shape[0]:
            self.pixel_changed.emit(None); return
        x, y = math.floor(point.x()), math.floor(point.y())
        self.pixel_changed.emit(dict(x=x, y=y, value=int(self.gray[y, x])))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.notify_view(); self.update_pixel()

    def wheelEvent(self, event):
        if self.image is None or self.drag_origin is not None or self.pan_origin is not None: return
        self.update_geometry()
        anchor = event.posF()
        if not self.image_rect.contains(anchor): anchor = QPointF(self.width() / 2, self.height() / 2)
        scale = self.image_rect.width() / self.image.width()
        self.zoom_at(scale * 1.25 ** max(-10., min(10., event.angleDelta().y() / 120.)), anchor)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and not self.roi_mode: self.fit_view()

    def leaveEvent(self, event):
        self.hover_pos = None; self.pixel_changed.emit(None)
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.drag_origin = self.drag_end = self.pan_origin = None; self.update(); event.accept()
        else: super().keyPressEvent(event)

    def clear_roi(self):
        self.roi = None
        self.roi_changed.emit(None)
        self.update()

    def mousePressEvent(self, event):
        if self.image is not None and event.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan_origin = QPointF(event.pos()); self.pan_start = QPointF(self.pan)
            self.drag_origin = self.drag_end = None
            return
        if self.roi_mode and event.button() == Qt.LeftButton:
            self.drag_origin = self.to_pixel(event.pos())
            self.drag_end = self.drag_origin

    def mouseMoveEvent(self, event):
        self.hover_pos = QPointF(event.pos())
        if self.pan_origin is not None:
            self.pan = self.pan_start + QPointF(event.pos()) - self.pan_origin
            self.constrain_pan(); self.update()
        self.update_pixel()
        if self.drag_origin is not None:
            point = self.to_pixel(event.pos(), clamp=True)
            if point is not None:
                self.drag_end = point
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan_origin = None; return
        if event.button() != Qt.LeftButton: return
        if self.drag_origin is not None and self.drag_end is not None:
            self.drag_end = self.to_pixel(event.pos(), clamp=True)
            rectangle = QRectF(self.drag_origin, self.drag_end).normalized()
            x, y = math.floor(rectangle.left()), math.floor(rectangle.top())
            w, h = math.ceil(rectangle.right()) - x, math.ceil(rectangle.bottom()) - y
            if w >= 4 and h >= 4:
                self.roi = [x, y, min(w, self.image.width() - x), min(h, self.image.height() - y)]
                self.roi_changed.emit(self.roi)
            self.drag_origin = self.drag_end = None
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colors = colors_for(self)
        painter.fillRect(self.rect(), QColor(colors["preview"]))
        if self.image is None:
            painter.setPen(QColor("#1b2939"))
            for x in range(0, self.width(), 40):
                painter.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), 40):
                painter.drawLine(0, y, self.width(), y)
            painter.setPen(QColor("#60758b"))
            painter.setFont(QFont("Microsoft YaHei UI", 12))
            painter.drawText(self.rect(), Qt.AlignCenter, self.empty_text)
            return
        self.update_geometry()
        scale = self.image_rect.width() / self.image.width()
        width, height = self.image_rect.width(), self.image_rect.height()
        painter.drawImage(self.image_rect, self.image)
        if self.highlight_image is not None:
            painter.drawImage(self.image_rect, self.highlight_image)
        if self.grid:
            color = QColor(colors["accent"])
            color.setAlpha(100)
            painter.setPen(QPen(color, 1))
            for ratio in (1 / 3, 2 / 3):
                x = self.image_rect.left() + width * ratio
                y = self.image_rect.top() + height * ratio
                painter.drawLine(QPointF(x, self.image_rect.top()), QPointF(x, self.image_rect.bottom()))
                painter.drawLine(QPointF(self.image_rect.left(), y), QPointF(self.image_rect.right(), y))
        if self.crosshair:
            center = self.image_rect.center()
            color = QColor(colors["accent"])
            color.setAlpha(200)
            painter.setPen(QPen(color, 1))
            painter.drawLine(QPointF(center.x() - 28, center.y()), QPointF(center.x() + 28, center.y()))
            painter.drawLine(QPointF(center.x(), center.y() - 28), QPointF(center.x(), center.y() + 28))
            painter.drawEllipse(center, 9, 9)
        painter.setPen(QPen(QColor(colors["accent"]), 1.5))
        rectangle = None
        if self.drag_origin is not None and self.drag_end is not None:
            rectangle = QRectF(self.drag_origin, self.drag_end).normalized()
        elif self.roi:
            rectangle = QRectF(*self.roi)
        if rectangle is not None:
            target = QRectF(self.image_rect.left() + rectangle.left() * scale,
                            self.image_rect.top() + rectangle.top() * scale,
                            rectangle.width() * scale, rectangle.height() * scale)
            color = QColor(colors["accent"])
            color.setAlpha(28)
            painter.fillRect(target, color)
            painter.drawRect(target)
        for x, y in self.corners:
            point = QPointF(self.image_rect.left() + (x + .5) * scale, self.image_rect.top() + (y + .5) * scale)
            painter.drawEllipse(point, 2.8, 2.8)


class PreviewControls(QWidget):
    def __init__(self, canvas):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(5)
        row = QHBoxLayout(); layout.addLayout(row)
        self.fit_button = QPushButton('适应窗口'); self.fit_button.clicked.connect(canvas.fit_view)
        self.native_button = QPushButton('1:1'); self.native_button.clicked.connect(canvas.native_view)
        self.native_button.setToolTip('1 个原图像素对应 1 个屏幕像素，计入系统显示缩放；不修改原图。')
        self.scale_label = QLabel('—'); self.pixel_label = QLabel('移动鼠标查看原图灰度')
        self.pixel_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.pixel_label.setWordWrap(True)
        for widget in (self.fit_button, self.native_button, self.scale_label): row.addWidget(widget)
        row.addWidget(self.pixel_label, 1)
        canvas.pixel_changed.connect(self.show_pixel)
        canvas.view_changed.connect(self.show_scale)
        highlights = QHBoxLayout()
        self.highlight_selector = QComboBox()
        self.highlight_selector.addItems(('像素高亮：关闭', '高亮饱和 · 255', '高亮暗部 · 0–4', '同时高亮饱和与暗部'))
        self.highlight_selector.setAccessibleName('原图像素高亮')
        self.highlight_selector.setCurrentIndex(canvas.highlight_mode)
        self.highlight_selector.currentIndexChanged.connect(canvas.set_highlight_mode)
        canvas.highlight_changed.connect(self.highlight_selector.setCurrentIndex)
        self.highlight_note = QLabel()
        self.highlight_note.setTextFormat(Qt.PlainText); self.highlight_note.setWordWrap(True)
        self.highlight_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        explanation = ('红色：灰度 255；蓝色：灰度 0–4。仅高亮全图对应像素，不改灰度读数、ROI、保存原图或设备参数。'
                       '暗部不一定是欠曝，饱和比例也不能单独判断条纹质量。缩小预览可能看不到单个极值像素，可用 1:1 检查。')
        self.highlight_selector.setToolTip(explanation); self.highlight_note.setToolTip(explanation)
        self.highlight_selector.currentIndexChanged.connect(self.show_highlight_note)
        highlights.addWidget(self.highlight_selector); highlights.addWidget(self.highlight_note, 1)
        layout.addLayout(highlights); self.show_highlight_note(canvas.highlight_mode)
        self.show_scale(0., True)

    def show_highlight_note(self, mode):
        self.highlight_note.setText(('不改变原图和灰度读数' if mode == 0 else
            ('红：255' if mode == 1 else '蓝：0–4' if mode == 2 else '红：255 · 蓝：0–4') + ' · 全图显示，不随 ROI 裁剪'))

    def show_pixel(self, value):
        text = (f'x {value["x"]} · y {value["y"]} · 灰度 {value["value"]}' if value else '移动鼠标查看原图灰度')
        self.pixel_label.setText(text); self.pixel_label.setToolTip(text + '\n坐标从 0 开始，灰度直接取自当前原图，叠加层不计入。')

    def show_scale(self, percent, fitted):
        self.scale_label.setText(f'{percent:.1f}%' if percent else '—')
        self.scale_label.setToolTip('适应窗口' if fitted else '手动缩放')
        self.fit_button.setEnabled(percent > 0); self.native_button.setEnabled(percent > 0)


class Histogram(QFrame):
    def __init__(self):
        super().__init__()
        self.values = [0] * 256
        self.setMinimumHeight(64)
        self.setMaximumHeight(90)

    def set_values(self, values):
        self.values = values
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        colors = colors_for(self)
        painter.fillRect(self.rect(), QColor(colors["inset"]))
        painter.setPen(QPen(QColor(colors["accent"]), max(1.0, self.width() / 128)))
        reduced = [sum(self.values[i:i + 2]) for i in range(0, 256, 2)]
        heights = [math.log1p(v) for v in reduced]
        maximum = max(heights) or 1
        for index, height in enumerate(heights):
            x = (index + 0.5) * self.width() / 128
            painter.drawLine(QPointF(x, self.height() - 3),
                             QPointF(x, self.height() - 3 - height / maximum * (self.height() - 10)))


class StageDial(QFrame):
    def __init__(self):
        super().__init__()
        self.angle = None
        self.demo = False
        self.setMinimumSize(150, 130)
        self.setMaximumHeight(180)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colors = colors_for(self)
        # Reserve a separate baseline for the caption in compact side panels.
        center = QPointF(self.width() / 2, (self.height() - 26) / 2)
        radius = min(self.width() / 2 - 4, (self.height() - 28) / 2)
        painter.setPen(QPen(QColor(colors["dial"]), 1))
        for i in range(60):
            angle = math.radians(i * 6 - 90)
            inner = radius - (8 if i % 5 == 0 else 4)
            painter.drawLine(center + QPointF(math.cos(angle) * inner, math.sin(angle) * inner),
                             center + QPointF(math.cos(angle) * radius, math.sin(angle) * radius))
        painter.setPen(QPen(QColor(colors["line"]), 2))
        painter.drawEllipse(center, radius - 14, radius - 14)
        if self.angle is not None:
            angle = math.radians(self.angle - 90)
            painter.setPen(QPen(QColor(colors["accent"]), 3))
            painter.drawLine(center, center + QPointF(math.cos(angle) * (radius - 18),
                                                      math.sin(angle) * (radius - 18)))
        painter.setPen(QColor(colors["text"]))
        painter.setFont(QFont("Segoe UI", 21, QFont.DemiBold))
        painter.drawText(QRectF(0, center.y() - 18, self.width(), 34), Qt.AlignCenter,
                         f"{self.angle:.1f}°" if self.angle is not None else "—")
        painter.setPen(QColor(colors["secondary"]))
        painter.setFont(QFont("Microsoft YaHei UI", 10))
        painter.drawText(QRectF(0, self.height() - 25, self.width(), 25), Qt.AlignCenter,
                         "演示角度" if self.demo else "输出角度待标定")
