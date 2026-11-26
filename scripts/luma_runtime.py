"""Application resources and user data stay separate in a frozen Windows build."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile


APP_VERSION = '0.1.0-preview.89'


def resource_root():
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parents[1]


def data_root():
    explicit = os.environ.get('LUMA_DATA_DIR')
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            raise ValueError('LUMA_DATA_DIR 必须是绝对路径')
        return path.resolve()
    if getattr(sys, 'frozen', False):
        return (Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'LumaScanner').resolve()
    return resource_root()


def initialize_data(root=None):
    root = Path(root) if root is not None else data_root()
    root.mkdir(parents=True, exist_ok=True)
    # Prove writable before starting threads or opening device connections.
    with tempfile.NamedTemporaryFile(prefix='.luma_write_', dir=root, delete=True) as stream:
        stream.write(b'write check')
        stream.flush()
        os.fsync(stream.fileno())
    configs = root / 'configs'
    configs.mkdir(exist_ok=True)
    guard = configs / 'turntable_motion_guard.json'
    try:
        with guard.open('x', encoding='utf-8') as stream:
            json.dump(dict(locked=True, reason='此数据目录尚未载入本机转台验收资料，运动保持锁定。'),
                      stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        pass  # Never overwrite local commissioning or infer it from another installation.
    return root


def save_preferences(path, changes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        preferences = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        preferences = {}
    if not isinstance(preferences, dict):
        raise ValueError('本地设置格式无效，已保留原文件')
    preferences.update(changes)
    content = json.dumps(preferences, ensure_ascii=False, allow_nan=False, indent=2)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.preferences_',
                                         suffix='.tmp', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def launch_command(demo=False, theme='light', root=None):
    command = [sys.executable]
    if not getattr(sys, 'frozen', False):
        command += ['-X', 'utf8', str(resource_root() / 'scripts' / 'scanner_workbench.py')]
    command += ['--data-dir', str(root or data_root()), '--theme', theme]
    if demo:
        command.append('--demo')
    return command


def build_info():
    try:
        value = json.loads((resource_root() / 'build_info.json').read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_startup_error(message, root=None):
    """Also works when PyQt/OpenCV or the requested data directory cannot be opened."""
    try:
        directory = (Path(root) if root else data_root()) / 'results' / 'workbench' / 'startup'
        directory.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError):
        directory = Path(tempfile.gettempdir())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='luma_startup_' + stamp,
                                     suffix='.log', dir=directory, delete=False) as stream:
        stream.write(f'Luma {APP_VERSION}\nPython {sys.version}\n{message}')
        return Path(stream.name)
