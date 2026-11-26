"""Read-only pixel-accurate stripe overlays and cross-section intensity plot."""
import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView, QWidget


COLORS = {'accepted': '#50e3b2', 'low_contrast': '#9aa7bb', 'saturated': '#ff647c',
          'at_roi_edge': '#e8be64', 'ambiguous': '#b996ff'}


def pen(color, width=1.5):
    value = QPen(QColor(color), width)
    value.setCosmetic(True)
    return value


class StripeView(QGraphicsView):
    pixel_selected = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor('#101927'))
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setMinimumSize(320, 240)
        self.gray = None
        self.paths = []
        self.profile_line = None
        self.auto_fit = True
        self.overlay_visible = True

    def clear(self):
        self.scene().clear()
        self.gray, self.profile_line = None, None
        self.paths = []

    def set_frame(self, gray, profile, details):
        self.clear()
        self.gray = gray
        pixels = np.ascontiguousarray(gray)
        image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format_Grayscale8).copy()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(QRectF(0, 0, pixels.shape[1], pixels.shape[0]))
        for status, color in COLORS.items():
            path = QPainterPath()
            for item in details:
                if item['status'] != status:
                    continue
                # QImage pixel i occupies [i, i+1]; OpenCV's integer center is i.
                x, y = item['center_pixel'] or item['peak_pixel']
                x, y = x + .5, y + .5
                path.moveTo(x - 1., y)
                path.lineTo(x + 1., y)
                if status != 'accepted':
                    path.moveTo(x, y - 1.)
                    path.lineTo(x, y + 1.)
            graphic = self.scene().addPath(path, pen(color, 1.5))
            graphic.setVisible(self.overlay_visible)
            self.paths.append(graphic)
        roi = self.scene().addRect(QRectF(*profile['roi']), pen('#5bbaff', 1.))
        self.paths.append(roi)
        roi.setVisible(self.overlay_visible)
        self.fit()

    def show_overlay(self, visible):
        self.overlay_visible = visible
        for item in self.paths:
            item.setVisible(visible)

    def fit(self):
        self.auto_fit = True
        if self.gray is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def actual_size(self):
        self.auto_fit = False
        self.resetTransform()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit()

    def wheelEvent(self, event):
        if self.gray is None:
            return
        self.auto_fit = False
        current = self.transform().m11()
        target = min(32., max(.01, current * 1.2 ** (event.angleDelta().y() / 120)))
        self.scale(target / current, target / current)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.gray is not None:
            point = self.mapToScene(event.pos())
            x, y = math.floor(point.x()), math.floor(point.y())
            if 0 <= x < self.gray.shape[1] and 0 <= y < self.gray.shape[0]:
                self.pixel_selected.emit(x, y)
        super().mousePressEvent(event)

    def select_profile(self, profile, index):
        if self.profile_line is not None:
            self.scene().removeItem(self.profile_line)
        x, y, w, h = profile['roi']
        if profile['scan_axis'] == 'rows':
            line = (x, y + index + .5, x + w, y + index + .5)
        else:
            line = (x + index + .5, y, x + index + .5, y + h)
        self.profile_line = self.scene().addLine(*line, pen('#f3f6ff', 1.))

    def mark_vertex(self, pixel):
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), 6, 6)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            path.moveTo(6 * dx, 6 * dy)
            path.lineTo(10 * dx, 10 * dy)
        for color, width in (('#101927', 4), ('#ffffff', 1.5)):
            item = self.scene().addPath(path, pen(color, width))
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            item.setPos(pixel[0] + .5, pixel[1] + .5)
            item.setZValue(2)


class ProfilePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.values = self.detail = None
        self.offset, self.threshold, self.axis = 0, 0., 0
        self.setMinimumHeight(125)
        self.setMaximumHeight(160)

    def set_profile(self, values, detail, offset, threshold, axis):
        self.values, self.detail = values, detail
        self.offset, self.threshold, self.axis = offset, threshold, axis
        self.update()

    def clear(self):
        self.values = self.detail = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#101927'))
        painter.setPen(QColor('#a5b1c2'))
        if self.values is None:
            painter.drawText(self.rect(), Qt.AlignCenter, '点击原图，查看该行或列的灰度剖面')
            return
        rect = QRectF(36, 16, max(1, self.width() - 48), max(1, self.height() - 40))
        x = lambda value: rect.left() + value / max(1, len(self.values) - 1) * rect.width()
        y = lambda value: rect.bottom() - value / 255 * rect.height()
        painter.drawText(3, round(rect.top()) + 4, '255')
        painter.drawText(20, round(rect.bottom()), '0')
        painter.drawText(round(rect.left()), self.height() - 5, str(self.offset))
        painter.drawText(self.width() - 65, self.height() - 5, f'{self.offset + len(self.values) - 1} px')
        painter.setPen(pen('#415268', 1.))
        painter.drawRect(rect)
        painter.save()
        painter.setClipRect(rect.adjusted(-1, -1, 1, 1))
        path = QPainterPath(QPointF(x(0), y(float(self.values[0]))))
        for index, value in enumerate(self.values[1:], 1):
            path.lineTo(x(index), y(float(value)))
        painter.setPen(pen('#dce6f5', 1.))
        painter.drawPath(path)
        painter.setPen(pen('#e8be64', 1.))
        threshold = self.detail['background'] + self.threshold
        painter.drawLine(QPointF(rect.left(), y(threshold)), QPointF(rect.right(), y(threshold)))
        center = self.detail.get('center_pixel')
        position = center[self.axis] if center else self.detail['peak_pixel'][self.axis]
        painter.setPen(pen(COLORS[self.detail['status']], 1.5))
        painter.drawLine(QPointF(x(position - self.offset), rect.top()), QPointF(x(position - self.offset), rect.bottom()))
        painter.restore()
