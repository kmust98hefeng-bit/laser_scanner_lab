"""Apple-inspired local surfaces: translucent controls, two semantic palettes.

Alpha surfaces blend within the app. This does not enable OS backdrop blur or
make the camera pixels translucent.
"""
import re

from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap
from PyQt5.QtWidgets import QLabel, QWidget


THEMES = {
    "light": dict(name="云雾白", text="#1d1d1f", secondary="#626772", muted="#737b89",
        accent="#0068d9", warning="#975207", danger="#b42336", preview="#0d1015",
        base="#f5f6fa", inset="#edf0f6", line="#cbd2de", dial="#bac4d2",
        bg1="#f8faff", bg2="#e9edf8", bg3="#f4eff8", sidebar="rgba(255,255,255,128)",
        card="rgba(255,255,255,172)", border="rgba(255,255,255,230)",
        button1="rgba(255,255,255,200)", button2="rgba(244,247,252,120)",
        button_edge="rgba(131,149,180,65)", hover="rgba(255,255,255,245)",
        press="rgba(191,210,240,115)", field="rgba(255,255,255,150)",
        selection="rgba(0,122,255,24)", selected="#0068d9", disabled="#929aa8",
        primary1="rgba(0,122,255,218)", primary2="rgba(40,100,230,190)",
        primary_text="#ffffff", primary_disabled="rgba(0,122,255,35)",
        danger_bg="rgba(255,80,97,20)", danger_edge="rgba(215,62,77,65)",
        table="rgba(255,255,255,100)", alternate="rgba(228,234,245,85)",
        badge="rgba(255,255,255,120)", tab="rgba(124,140,169,14)",
        tab_selected="rgba(255,255,255,220)", shadow="rgba(53,75,115,30)"),
    "dark": dict(name="深空灰", text="#f4f5f8", secondary="#b4bac7", muted="#9aa3b3",
        accent="#72b3ff", warning="#f6bf7b", danger="#ffacb5", preview="#0b0d12",
        base="#242731", inset="#20232d", line="#414959", dial="#505b71",
        bg1="#282b36", bg2="#171c29", bg3="#2d2739", sidebar="rgba(27,30,40,150)",
        card="rgba(52,57,72,138)", border="rgba(220,230,255,30)",
        button1="rgba(238,244,255,28)", button2="rgba(220,230,255,10)",
        button_edge="rgba(231,239,255,42)", hover="rgba(238,244,255,45)",
        press="rgba(100,155,235,55)", field="rgba(10,15,26,65)",
        selection="rgba(90,157,255,40)", selected="#a2ccff", disabled="#777f90",
        primary1="rgba(71,149,255,205)", primary2="rgba(46,105,225,170)",
        primary_text="#ffffff", primary_disabled="rgba(78,147,245,35)",
        danger_bg="rgba(255,100,115,28)", danger_edge="rgba(255,138,150,60)",
        table="rgba(15,21,34,50)", alternate="rgba(225,233,255,7)",
        badge="rgba(235,242,255,12)", tab="rgba(0,0,0,30)",
        tab_selected="rgba(225,235,255,30)", shadow="rgba(0,0,0,55)"),
}


# Existing labels carry their semantic intent through their original palette.
BRIGHT = {"#edf4fc", "#f1f7ff", "#f2f8ff", "#f0f6ff", "#eff6ff", "#cad9e9", "#c9d8e9", "#d1dfec"}
WARN = {"#efbd75", "#f2bf73", "#f1c17e", "#d4ae76", "#f1b580"}
ACCENTS = {"#6ce2c3", "#8cf0d6", "#83ebd0"}


def readable_type(source):
    """Raise small UI type consistently, including dynamically updated labels."""
    def resize(match):
        points = float(match.group(1))
        points += 2 if points <= 10 else 1 if points <= 12 else 0
        return f"font-size:{points:g}pt"
    return re.sub(r"font-size:\s*([0-9.]+)pt", resize, source)


def recolor_stylesheet(source, colors):
    def replace(match):
        value = match.group(0).lower()
        role = "text" if value in BRIGHT else "warning" if value in WARN else "accent" if value in ACCENTS else "secondary"
        return colors[role]
    return readable_type(re.sub(r"#[0-9a-fA-F]{6}\b", replace, source))


def label_style(label, source):
    label.setProperty("theme_source_style", source)
    colors = getattr(label.window(), "theme_colors", THEMES["light"])
    label.setStyleSheet(recolor_stylesheet(source, colors))


def colors_for(widget):
    return getattr(widget.window(), "theme_colors", THEMES["light"])


QSS = """
QMainWindow, QWidget#shell {
 background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 @bg1,stop:0.55 @bg2,stop:1 @bg3); color:@text;
}
QWidget {color:@text; font-family:'Microsoft YaHei UI'; font-size:9pt; background:transparent;}
QMenuBar {background:@base; color:@text; border-bottom:1px solid @line; padding:3px 8px;}
QMenuBar::item {padding:5px 12px; border-radius:5px; background:transparent;}
QMenuBar::item:selected, QMenu::item:selected {background:@selection; color:@selected;}
QMenu {background:@base; color:@text; border:1px solid @line; padding:5px;}
QMenu::item {padding:8px 30px 8px 16px; border-radius:4px;}
QMenu::item:disabled {color:@disabled;}
QMenu::separator {height:1px; background:@line; margin:5px 8px;}
QFrame#sidebar {background:@sidebar; border-right:1px solid @border;}
QFrame#card {background:@card; border:1px solid @border; border-radius:18px;}
QFrame#preview {background:@preview; border-radius:12px;}
QLabel {background:transparent; border:none;}
QLabel#badge {background:@badge; border:1px solid @button_edge; border-radius:10px; padding:7px 10px; font-size:8pt;}
QPushButton, QToolButton {
 background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 @button1,stop:1 @button2);
 color:@text; border:1px solid @button_edge; border-radius:10px;
 padding:8px 12px; min-height:16px; font-weight:500;
}
QPushButton:hover, QToolButton:hover {background:@hover; border-color:@line;}
QPushButton:pressed, QToolButton:pressed {background:@press;}
QPushButton:focus, QToolButton:focus {border-color:@accent;}
QPushButton:disabled, QToolButton:disabled {color:@disabled; background:@tab; border-color:@border;}
QPushButton#primary {background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 @primary1,stop:1 @primary2);
 color:@primary_text; border:1px solid rgba(195,224,255,95); font-weight:600;}
QPushButton#primary:hover {background:rgba(30,130,255,235);}
QPushButton#primary:pressed {background:rgba(0,95,215,235);}
QPushButton#primary:disabled {background:@primary_disabled; color:@disabled; border-color:@border;}
QPushButton#danger {background:@danger_bg; color:@danger; border-color:@danger_edge; font-weight:600;}
QPushButton#danger:hover {background:rgba(245,95,110,55);}
QPushButton#danger:disabled {color:@disabled; border-color:@border; background:@tab;}
QPushButton#nav {background:transparent; border:none; color:@secondary; text-align:left;
 padding:13px 14px; border-radius:11px; font-size:10pt;}
QPushButton#nav:hover {background:@button1; color:@text;}
QPushButton#nav:checked {background:@selection; color:@selected; font-weight:600;}
QPushButton#appearance {font-size:8pt; padding:7px 8px; background:transparent; border-color:transparent; border-radius:8px;}
QPushButton#appearance:checked {background:@tab_selected; color:@selected; border:1px solid @button_edge;}
QFrame#appearance {background:@tab; border:1px solid @button_edge; border-radius:11px;}
QToolButton:checked {color:@selected; background:@selection; border-color:@button_edge;}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {background:@field; color:@text;
 border:1px solid @button_edge; border-radius:9px; padding:7px 9px; min-height:18px;
 selection-background-color:@selection; selection-color:@text;}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {border-color:@accent;}
QComboBox::drop-down {border:none; width:20px;}
QComboBox QAbstractItemView {background:@base; color:@text; selection-background-color:@selection;}
QCheckBox {spacing:7px; color:@secondary;}
QCheckBox::indicator {width:14px; height:14px; border:1px solid @line; border-radius:5px; background:@field;}
QCheckBox::indicator:checked {background:@accent; border-color:@accent;}
QScrollArea {background:transparent; border:none;}
QScrollBar:vertical {background:transparent; width:12px; margin:2px;}
QScrollBar::handle:vertical {background:@dial; border-radius:4px; min-height:30px;}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0;}
QScrollBar:horizontal {background:transparent; height:12px; margin:2px;}
QScrollBar::handle:horizontal {background:@dial; min-width:30px; border-radius:4px;}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {width:0;}
QPlainTextEdit {background:@field; border:1px solid @button_edge; border-radius:11px;
 color:@secondary; padding:8px; font-family:'Consolas'; font-size:9pt;}
QTableWidget {background:@table; alternate-background-color:@alternate; border:1px solid @button_edge;
 border-radius:11px; gridline-color:@line; selection-background-color:@selection; selection-color:@text;}
QTableWidget::item {padding:9px; border-bottom:1px solid @border;}
QHeaderView::section {background:@tab; color:@secondary; border:none; padding:11px; font-weight:500;}
QTableCornerButton::section {background:@tab; border:none;}
QSplitter::handle {background:transparent; width:10px;}
QToolTip {background:@base; color:@text; border:1px solid @line; padding:8px;}
QMessageBox, QDialog {background:@base;}
QTabWidget::pane {border:none; margin-top:8px;}
QTabBar::tab {background:@tab; color:@secondary; padding:10px 24px; border:1px solid transparent; border-radius:9px; margin:2px;}
QTabBar::tab:selected {color:@selected; border-color:@button_edge; background:@tab_selected;}
"""


def stylesheet(c):
    return readable_type(re.sub(r"@([a-z_0-9]+)", lambda match: c[match.group(1)], QSS))


def apply_theme(window, name):
    colors = THEMES[name]
    window.theme_colors = colors
    palette = QPalette()
    for role, key in [(QPalette.Window, "base"), (QPalette.WindowText, "text"),
                      (QPalette.Base, "inset"), (QPalette.AlternateBase, "base"),
                      (QPalette.Text, "text"), (QPalette.Button, "base"),
                      (QPalette.ButtonText, "text"), (QPalette.ToolTipText, "text"),
                      (QPalette.ToolTipBase, "base"), (QPalette.Highlight, "accent")]:
        palette.setColor(role, QColor(colors[key]))
    palette.setColor(QPalette.HighlightedText, QColor("white"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(colors["disabled"]))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(colors["disabled"]))
    window.setPalette(palette)
    window.setStyleSheet(stylesheet(colors))
    for label in window.findChildren(QLabel):
        source = label.property("theme_source_style")
        if source:
            label.setStyleSheet(recolor_stylesheet(source, colors))
    for widget in window.findChildren(QWidget):
        widget.update()


def nav_icon(index, color):
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if index == 0:
        p.drawRoundedRect(QRectF(3, 6, 18, 14), 3, 3)
        p.drawEllipse(QRectF(8, 9, 8, 8))
        p.drawLine(7, 6, 9, 3); p.drawLine(9, 3, 15, 3); p.drawLine(15, 3, 17, 6)
    elif index == 1:
        for x in (4, 11):
            for y in (4, 11):
                p.drawRoundedRect(QRectF(x, y, 6, 6), 1, 1)
        p.drawLine(19, 14, 19, 22); p.drawLine(15, 18, 23, 18)
    elif index == 2:
        p.drawRoundedRect(QRectF(5, 3, 15, 17), 2, 2)
        p.drawLine(3, 7, 3, 22); p.drawLine(3, 22, 16, 22)
        p.drawLine(8, 8, 17, 8); p.drawLine(8, 12, 17, 12); p.drawLine(8, 16, 14, 16)
    elif index == 3:
        for y, x in ((6, 9), (12, 16), (18, 7)):
            p.drawLine(3, y, 21, y)
            p.setBrush(QColor(color))
            p.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
            p.setBrush(Qt.NoBrush)
    elif index == 7:
        p.drawRoundedRect(QRectF(1, 7, 22, 12), 3, 3)
        for x in (4, 13):
            p.drawEllipse(QRectF(x, 10, 6, 6))
    elif index == 6:
        p.drawEllipse(QRectF(3, 7, 18, 13))
        p.drawLine(12, 3, 12, 10)
        p.drawLine(9, 6, 12, 3)
        p.drawLine(12, 3, 15, 6)
        for x, y in ((6, 13), (12, 17), (18, 13)):
            p.drawEllipse(QRectF(x - 1, y - 1, 2, 2))
    elif index == 5:
        for start, end in [((12, 2), (21, 7)), ((21, 7), (21, 17)), ((21, 17), (12, 22)),
                           ((12, 22), (3, 17)), ((3, 17), (3, 7)), ((3, 7), (12, 2)),
                           ((3, 7), (12, 12)), ((12, 12), (21, 7)), ((12, 12), (12, 22))]:
            p.drawLine(*start, *end)
    else:
        p.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2)
        p.drawLine(5, 14, 9, 14)
        p.drawLine(9, 14, 12, 9)
        p.drawLine(12, 9, 15, 16)
        p.drawLine(15, 16, 19, 12)
    p.end()
    return QIcon(pixmap)
