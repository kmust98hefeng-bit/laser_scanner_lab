"""Interactive orthographic point-cloud inspection without a GPU dependency."""
import numpy as np
from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget


def view_rotation(index):
    if index == 0:
        right = np.array([1., -1., 0.]) / np.sqrt(2)
        up = np.array([-1., -1., 2.]) / np.sqrt(6)
    else:
        right, up = np.eye(3)[list(((0, 1), (0, 2), (1, 2))[index - 1])]
    return np.vstack((right, up, np.cross(right, up)))


class CloudPreview(QWidget):
    measurement_changed = pyqtSignal(object)
    view_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._points = None
        self.indices = np.empty(0, dtype=int)
        self.center = np.zeros(3)
        self.radius = 1.
        self.rotation = view_rotation(0)
        self.zoom = 1.
        self.pan = np.zeros(2)
        self.selection = []
        self.measure_enabled = False
        self._press = None
        self._last = None
        self._dragged = False
        self.setMinimumHeight(320)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName('交互点云预览')
        self.setToolTip('左键拖动旋转；右键或中键平移；滚轮缩放；双击适配。测距开启后单击选择两个点。')

    @property
    def points(self):
        return self._points

    @points.setter
    def points(self, points):
        self.set_cloud(points)

    def set_cloud(self, points, indices=None):
        if points is None:
            data = None
        else:
            data = np.array(points, dtype=float, copy=True).reshape(-1, 3)
            if not np.isfinite(data).all():
                raise ValueError('点云含无效坐标')
        count = len(data) if data is not None else 0
        identities = np.arange(count) if indices is None else np.array(indices, dtype=int, copy=True)
        if identities.shape != (count,):
            raise ValueError('点云样本与顶点标识数量不一致')
        self._points, self.indices = data, identities
        if count:
            self.center = data.min(axis=0) / 2 + data.max(axis=0) / 2
            self.radius = max(float(np.linalg.norm(data - self.center, axis=1).max()), 1e-9)
        else:
            self.center, self.radius = np.zeros(3), 1.
        self.clear_measurement()
        self.fit_view()

    def set_view(self, index):
        if 0 <= index <= 3:
            self.rotation = view_rotation(index)
            self.fit_view()

    def fit_view(self):
        self.pan = np.zeros(2)
        self.zoom = 1.
        self.update()

    def set_measure_enabled(self, enabled):
        self.measure_enabled = bool(enabled)
        self.setCursor(Qt.CrossCursor if enabled else Qt.OpenHandCursor)

    def clear_measurement(self):
        self.selection = []
        self.measurement_changed.emit(None)
        self.update()

    def projection(self):
        if self._points is None or not len(self._points):
            return np.empty((0, 2)), np.empty(0), 1.
        transformed = (self._points - self.center) @ self.rotation.T
        scale = max(1., min(self.width(), self.height()) - 64) / (2 * self.radius) * self.zoom
        screen = transformed[:, :2] * (scale, -scale)
        screen += np.array([self.width() / 2, self.height() / 2]) + self.pan
        return screen, transformed[:, 2], scale

    def pick(self, x, y):
        screen, depth, _ = self.projection()
        if not len(screen):
            return None
        distances = np.linalg.norm(screen - (x, y), axis=1)
        near = np.flatnonzero(distances <= 10.)
        if not len(near):
            return None
        # For coincident projections choose the front surface, never a hidden point.
        closest = near[distances[near] <= distances[near].min() + 1.5]
        return int(closest[np.argmax(depth[closest])])

    def select_point(self, x, y):
        index = self.pick(x, y)
        if index is None:
            return
        if len(self.selection) == 2:
            self.selection = []
        if index not in self.selection:
            self.selection.append(index)
        payload = dict(indices=[int(self.indices[i]) for i in self.selection],
                       points_mm=self._points[self.selection].tolist())
        if len(self.selection) == 2:
            delta = self._points[self.selection[1]] - self._points[self.selection[0]]
            payload.update(delta_mm=delta.tolist(), distance_mm=float(np.linalg.norm(delta)))
        self.measurement_changed.emit(payload)
        self.update()

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            self._press = self._last = np.array([event.x(), event.y()], dtype=float)
            self._dragged = False
            event.accept()

    def mouseMoveEvent(self, event):
        if self._last is None:
            return
        current = np.array([event.x(), event.y()], dtype=float)
        delta = current - self._last
        if not self._dragged and np.linalg.norm(current - self._press) < 3:
            return
        self._dragged = True
        self._last = current
        if event.buttons() & (Qt.RightButton | Qt.MiddleButton):
            self.pan += delta
        elif event.buttons() & Qt.LeftButton:
            a, b = delta * .01
            ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
            yaw = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
            pitch = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
            self.rotation = pitch @ yaw @ self.rotation
            self.view_changed.emit()
        self.update()

    def mouseReleaseEvent(self, event):
        if self._press is not None and not self._dragged and event.button() == Qt.LeftButton and self.measure_enabled:
            self.select_point(event.x(), event.y())
        self._press = self._last = None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.fit_view()

    def wheelEvent(self, event):
        old = self.zoom
        steps = np.clip(event.angleDelta().y() / 120., -8, 8)
        self.zoom = float(np.clip(old * (1.2 ** steps), .05, 50.))
        anchor = np.array([event.pos().x(), event.pos().y()]) - (self.width() / 2, self.height() / 2) - self.pan
        self.pan += anchor * (1 - self.zoom / old)
        self.update()
        event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor('#101722'))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 10, 10)
        screen, depth, scale = self.projection()
        if not len(screen):
            painter.setPen(QColor('#a4b3c6'))
            painter.drawText(self.rect(), Qt.AlignCenter, '载入点云后可旋转、缩放和查看两点距离')
            return
        visible = ((screen[:, 0] >= 0) & (screen[:, 0] <= self.width())
                   & (screen[:, 1] >= 0) & (screen[:, 1] <= self.height()))
        colors = np.clip(((depth - depth.min()) / max(float(np.ptp(depth)), 1e-12) * 15).astype(int), 0, 15)
        for group in range(16):
            points = screen[(colors == group) & visible]
            painter.setPen(QPen(QColor(45 + group * 7, 102 + group * 8, 166 + group * 5), 2))
            painter.drawPoints(QPolygonF([QPointF(float(x), float(y)) for x, y in points]))
        painter.setPen(QPen(QColor('#ffc778'), 2))
        if len(self.selection) == 2:
            a, b = screen[self.selection]
            painter.drawLine(QPointF(*a), QPointF(*b))
        painter.setBrush(QColor('#ffc778'))
        for label, index in zip(('A', 'B'), self.selection):
            x, y = screen[index]
            painter.drawEllipse(QPointF(x, y), 4, 4)
            painter.drawText(QPointF(x + 8, y - 8), label)
        origin = np.array([48., self.height() - 48.])
        for axis, name, color in zip(np.eye(3), ('X', 'Y', 'Z'), ('#f98c88', '#91d9a6', '#85baff')):
            projected = self.rotation @ axis
            tip = origin + projected[:2] * (30, -30)
            painter.setPen(QPen(QColor(color), 2))
            painter.drawLine(QPointF(*origin), QPointF(*tip))
            painter.drawText(QPointF(*(tip + (3, -3))), name)
        length = 10 ** np.floor(np.log10(80 / scale))
        length *= max(1, int(80 / scale / length))
        painter.setPen(QPen(QColor('#c2d3e5'), 1))
        start = QPointF(self.width() - 120, self.height() - 25)
        painter.drawLine(start, start + QPointF(length * scale, 0))
        painter.drawText(start + QPointF(0, -8), f'{length:.4g} mm')
