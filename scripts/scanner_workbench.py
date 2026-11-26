"""Launch the local desktop scanner workbench. Hardware is never auto-connected."""
import argparse
import os
from pathlib import Path
import sys
import traceback
from luma_runtime import APP_VERSION, initialize_data, write_startup_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Simulated camera and turntable; no hardware I/O")
    parser.add_argument('--version', action='version', version='Luma ' + APP_VERSION)
    parser.add_argument('--data-dir', type=Path, help='Folder containing captures, configs and results')
    parser.add_argument('--camera-discovery-report', type=Path, help='Write MVS enumeration and host interfaces to a new JSON file')
    parser.add_argument('--mvs-sdk-dir', help='MVS Python module directory for the discovery report')
    parser.add_argument("--theme", choices=("light", "dark"), help="Override the saved appearance")
    parser.add_argument("--screenshot", type=Path, help="Render a demo screenshot, then close")
    pages = ("workspace", "calibration", "sessions", "diagnostics", "servo", "reconstruction", "scan", "stereo")
    parser.add_argument("--page", choices=pages, default="workspace")
    parser.add_argument("--device-tab", choices=("camera", "turntable"), default="camera")
    parser.add_argument('--calibration-tab', choices=('camera', 'laser', 'axis', 'workflow'), default='camera')
    args = parser.parse_args()
    if args.camera_discovery_report and (args.demo or args.screenshot):
        parser.error('Camera discovery reports use hardware enumeration without a preview window')
    if args.mvs_sdk_dir and not args.camera_discovery_report:
        parser.error('--mvs-sdk-dir requires --camera-discovery-report')
    if args.camera_discovery_report and args.camera_discovery_report.exists():
        parser.error('Camera discovery report already exists; choose a new path')
    if args.data_dir is not None:
        os.environ['LUMA_DATA_DIR'] = str(args.data_dir.expanduser().resolve())
    initialize_data()
    if args.camera_discovery_report:
        from scanner_app.camera_discovery import write_discovery_report
        return write_discovery_report(args.camera_discovery_report, args.mvs_sdk_dir or os.environ.get('MVS_IMPORT_DIR'))
    if args.screenshot:
        if not args.demo:
            parser.error("Screenshots use --demo to prevent unattended hardware access")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QFont, QPalette, QColor, QFontDatabase, QIcon
    from PyQt5.QtWidgets import QApplication
    from scanner_app.window import Workbench
    from scanner_app.core import ROOT
    import cv2

    cv2.setNumThreads(2)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv[:1])
    # Windows' offscreen plugin has no system font enumeration. Register local
    # fonts explicitly so exported previews contain the same readable labels.
    if not QFontDatabase().families():
        for name in ("msyh.ttc", "msyhbd.ttc", "consola.ttf"):
            font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
            if font_path.exists():
                QFontDatabase.addApplicationFont(str(font_path))
    app.setApplicationName("Luma Scanner Workbench")
    app.setApplicationVersion(APP_VERSION)
    from luma_runtime import resource_root
    icon = resource_root() / 'assets' / 'luma.ico'
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 11))
    palette = QPalette()
    for role, color in [(QPalette.Window, "#161f2d"), (QPalette.WindowText, "#d9e4f1"),
                        (QPalette.Base, "#101927"), (QPalette.Text, "#d9e4f1"),
                        (QPalette.Button, "#202d40"), (QPalette.ButtonText, "#d9e4f1"),
                        (QPalette.Highlight, "#285c50"), (QPalette.HighlightedText, "#eafbf4")]:
        palette.setColor(role, QColor(color))
    app.setPalette(palette)

    from scanner_app.runtime_errors import RuntimeErrorController
    errors = RuntimeErrorController(ROOT, show_dialogs=not bool(args.screenshot))
    errors.install()
    try:
        window = Workbench(args.demo, theme=args.theme, persist_work=not bool(args.screenshot))
        errors.attach(window)
        if not args.screenshot:
            available = app.primaryScreen().availableGeometry()
            window.resize(min(1560, available.width() - 40), min(980, available.height() - 60))
        window.show()
        window.device_tabs.setCurrentIndex(1 if args.device_tab == "turntable" else 0)
        window.calibration_tabs.setCurrentIndex(('camera', 'laser', 'axis', 'workflow').index(args.calibration_tab))
        index = pages.index(args.page)
        window.nav.button(index).setChecked(True)
        window.switch_page(index)
        if args.screenshot:
            def save():
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                if not window.grab().save(str(args.screenshot.resolve())):
                    raise RuntimeError("Screenshot save failed")
                print(str(args.screenshot.resolve()), flush=True)
                window.close()
            QTimer.singleShot(1600, save)
        code = app.exec_()
        return 1 if errors.count else code
    finally:
        errors.restore()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        details = traceback.format_exc()
        try:
            path = write_startup_error(details)
        except OSError:
            path = '记录文件无法写入'
        message = f'工作台未能启动。请检查依赖和数据目录。\n\n详细记录：{path}\n\n{details.splitlines()[-1]}'
        if sys.stderr is not None:
            print(message, file=sys.stderr)
        noninteractive = ('--screenshot', '--camera-discovery-report')
        if sys.platform == 'win32' and not any(arg.split('=', 1)[0] in noninteractive for arg in sys.argv[1:]):
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, 'Luma 启动失败', 0x10)
        raise SystemExit(1)
