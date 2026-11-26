"""Live side-by-side preview for positioning the installed stereo rig's checkerboard."""
import argparse
import sys
from contextlib import ExitStack

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk


SERIALS = ("DB3020797", "DB3459285")
PATTERN = (11, 8)
TITLE = "双目实时预览"


def preview_frame(pixels, meta, laser=False):
    gray = np.frombuffer(pixels, np.uint8).reshape(meta["height"], meta["width"])
    scale = min(1., 840 / gray.shape[1])
    preview = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(preview, PATTERN, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if laser and not found:
        opened = cv2.morphologyEx(preview, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        normalized = cv2.convertScaleAbs(opened, alpha=220 / max(1, np.percentile(preview[::4, ::4], 95)))
        found, corners = cv2.findChessboardCornersSB(normalized, PATTERN, cv2.CALIB_CB_NORMALIZE_IMAGE)
    rgb = cv2.cvtColor(preview, cv2.COLOR_GRAY2RGB)
    if found:
        points = np.rint(corners[:, 0]).astype(np.int32)
        cv2.polylines(rgb, [cv2.convexHull(points)], True, (52, 232, 165), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(rgb, tuple(point), 2, (52, 232, 165), -1, cv2.LINE_AA)
    h, w = preview.shape
    image = QtGui.QImage(rgb.data, w, h, rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
    return image, found, meta["frame_number"]


class Capture(QtCore.QThread):
    pair = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, parent, exposure_us):
        super().__init__(parent)
        self.exposure_us = exposure_us

    def run(self):
        try:
            with ExitStack() as stack:
                sdk = load_sdk(DEFAULT_IMPORT)
                if hasattr(sdk.MvCamera, "MV_CC_Initialize"):
                    check(sdk.MvCamera.MV_CC_Initialize(), "Initialize")
                    stack.callback(lambda: check(sdk.MvCamera.MV_CC_Finalize(), "Finalize"))
                devices, descriptions = enumerate_devices(sdk, "gige")
                cameras = []
                for serial in SERIALS:
                    matches = [d for d in descriptions if d["serial"] == serial]
                    if len(matches) != 1:
                        raise RuntimeError(f"未找到相机 {serial}")
                    cameras.append(stack.enter_context(TriggerCamera(sdk, devices, matches[0]["index"], self.exposure_us, 0)))
                while not self.isInterruptionRequested():
                    # Read both cameras before detecting corners to keep the views close in time.
                    frames = [camera.capture(timeout_ms=2500) for camera in cameras]
                    if not self.isInterruptionRequested():
                        self.pair.emit([preview_frame(*frame, laser=self.exposure_us == 6000) for frame in frames])
        except Exception as exc:
            self.failed.emit(str(exc))


class View(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.image = QtGui.QImage()
        self.setMinimumSize(180, 150)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#101519"))
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
            area = QtCore.QRect(QtCore.QPoint(), size)
            area.moveCenter(self.rect().center())
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            painter.drawImage(area, self.image)


class Preview(QtWidgets.QWidget):
    def __init__(self, laser=False):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setStyleSheet("QWidget {background: #1c242b; color: #eef4f6; font-size: 15px;}"
                           "QPushButton {background: #36434b; padding: 6px 14px;}")
        outer = QtWidgets.QVBoxLayout(self)
        columns = QtWidgets.QHBoxLayout()
        outer.addLayout(columns, 1)
        self.panels = []
        for serial in SERIALS:
            column = QtWidgets.QVBoxLayout()
            title = QtWidgets.QLabel(f"MV-CS050-10GM   ·   {serial}")
            view = View()
            status = QtWidgets.QLabel("正在连接相机…")
            column.addWidget(title)
            column.addWidget(view, 1)
            column.addWidget(status)
            columns.addLayout(column, 1)
            self.panels.append((view, status))
        footer = QtWidgets.QHBoxLayout()
        self.message = QtWidgets.QLabel("激光预览 · 6 ms　观察两幅画面中光纹是否落在棋盘上。" if laser
                                        else "调整棋盘，让两幅画面都显示 88 / 88 个角点。")
        self.message.setWordWrap(True)
        footer.addWidget(self.message, 1)
        end = QtWidgets.QPushButton("结束预览")
        end.clicked.connect(self.close)
        footer.addWidget(end)
        outer.addLayout(footer)
        self.closing = False
        self.worker = Capture(self, 6000 if laser else 20000)
        self.worker.pair.connect(self.update_pair)
        self.worker.failed.connect(self.on_failure)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def update_pair(self, pair):
        if self.closing:
            return
        for (view, status), (image, found, number) in zip(self.panels, pair):
            view.image = image
            view.update()
            status.setStyleSheet("color: #62eab2" if found else "color: #ffca77")
            status.setText(f"{'88 / 88 个角点' if found else '未检出完整棋盘'}    ·    帧 {number}")
        self.setWindowTitle(f"{TITLE}   |   " + "   ·   ".join(
            f"{serial} #{number} ({'88/88' if found else '—'})" for serial, (_, found, number) in zip(SERIALS, pair)))

    def on_failure(self, detail):
        self.setWindowTitle(TITLE + "   |   连接中断")
        self.message.setText(f"相机预览中断：{detail}")
        for view, status in self.panels:
            view.image = QtGui.QImage()
            view.update()
            status.setText("已停止更新")

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.closing = True
            self.message.setText("正在释放两台相机…")
            self.worker.requestInterruption()
            event.ignore()
        else:
            event.accept()

    def on_finished(self):
        if self.closing:
            self.close()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    parser = argparse.ArgumentParser()
    parser.add_argument("--laser", action="store_true", help="Use the 6 ms stereo laser calibration exposure")
    window = Preview(laser=parser.parse_args(app.arguments()[1:]).laser)
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1450, int(screen.width() * .92)), min(830, int(screen.height() * .86)))
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec_())
