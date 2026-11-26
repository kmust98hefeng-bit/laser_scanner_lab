"""Build a fresh, versioned Windows app folder from the isolated build environment."""
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from luma_runtime import APP_VERSION, resource_root


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    if sys.platform != 'win32' or sys.maxsize <= 2**32:
        raise RuntimeError('Build with 64-bit Python on Windows')
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('Build inside an isolated virtual environment')
    root = resource_root()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6]
    version_name = APP_VERSION.replace('.', '_').replace('-', '_')
    work = root / '.build' / ('windows_' + stamp)
    destination = root / 'releases' / ('luma_' + version_name + '_' + stamp)
    work.mkdir(parents=True)
    destination.mkdir(parents=True)
    files = sorted(p for p in (root / 'scripts').rglob('*.py')
                   if '__pycache__' not in p.parts and not p.name.startswith('test_'))
    files += [root / 'configs' / 'p100s_factory_defaults.json', root / 'assets' / 'luma.svg',
              root / 'requirements' / 'requirements_app.txt', root / 'requirements' / 'requirements_build.txt',
              root / 'requirements' / 'requirements_test.txt',
              root / 'docs' / 'windows_app_quickstart.txt']
    source_files = {p.relative_to(root).as_posix(): digest(p) for p in files}
    source_digest = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode('utf-8')).hexdigest()
    dependencies = {d.metadata['Name']: d.version for d in metadata.distributions()}
    info = dict(schema=1, version=APP_VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256=source_digest, python=sys.version, dependencies=dependencies, source_files=source_files)
    info_file = work / 'build_info.json'
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage, QPainter
    from PyQt5.QtSvg import QSvgRenderer
    icon = QImage(256, 256, QImage.Format_ARGB32)
    icon.fill(Qt.transparent)
    painter = QPainter(icon)
    QSvgRenderer(str(root / 'assets' / 'luma.svg')).render(painter)
    painter.end()
    icon_file = work / 'luma.ico'
    if not icon.save(str(icon_file)):
        raise RuntimeError('Could not encode app icon')
    version_file = work / 'version.txt'
    version_file.write_text("""VSVersionInfo(ffi=FixedFileInfo(filevers=(0,1,0,0), prodvers=(0,1,0,0),
mask=0x3f, flags=0x2, OS=0x40004, fileType=0x1, subtype=0x0, date=(0,0)), kids=[
StringFileInfo([StringTable('040904B0', [StringStruct('FileDescription','Luma Scanner Workbench'),
StringStruct('FileVersion','0.1.0.0'), StringStruct('ProductName','Luma Scanner Workbench'),
StringStruct('ProductVersion','APP_VERSION_PLACEHOLDER'), StringStruct('OriginalFilename','LumaScanner.exe')])]),
VarFileInfo([VarStruct('Translation',[1033,1200])])])""".replace('APP_VERSION_PLACEHOLDER', APP_VERSION), encoding='utf-8')
    command = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onedir', '--windowed',
               '--name', 'LumaScanner', '--distpath', str(destination), '--workpath', str(work / 'pyinstaller'),
               '--specpath', str(work), '--paths', str(root / 'scripts'), '--icon', str(icon_file),
               '--version-file', str(version_file), '--add-data', str(info_file) + ';.',
               '--add-data', str(icon_file) + ';assets',
               '--add-data', str(root / 'configs' / 'p100s_factory_defaults.json') + ';configs',
               '--exclude-module', 'tkinter', '--exclude-module', 'IPython',
               '--exclude-module', 'matplotlib', '--exclude-module', 'scipy', '--exclude-module', 'PyQt5.QtWebEngineWidgets',
               str(root / 'scripts' / 'scanner_workbench.py')]
    environment = dict(os.environ, PYTHONUTF8='1', PYINSTALLER_CONFIG_DIR=str(root / '.build' / 'pyinstaller_cache'))
    with (work / 'build.log').open('w', encoding='utf-8') as stream:
        result = subprocess.run(command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Packaging failed; see {work / "build.log"}')
    app = destination / 'LumaScanner'
    shutil.copy2(root / 'docs' / 'windows_app_quickstart.txt', app / 'quickstart.txt')
    shutil.copy2(info_file, app / 'build_info.json')
    licenses = app / 'licenses'
    for distribution in metadata.distributions():
        notice = licenses / distribution.metadata['Name'] / 'METADATA.txt'
        notice.parent.mkdir(parents=True, exist_ok=True)
        notice.write_text(distribution.read_text('METADATA') or str(distribution.metadata), encoding='utf-8')
        for item in distribution.files or ():
            if item.name.lower().startswith(('license', 'copying', 'notice')):
                source = Path(distribution.locate_file(item))
                if source.is_file():
                    target = licenses / distribution.metadata['Name'] / (digest(source)[:8] + '_' + item.name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    for name in ('LICENSE.txt', 'LICENSE_PYTHON.txt'):
        python_license = Path(sys.base_prefix) / name
        if python_license.is_file():
            (licenses / 'Python').mkdir(parents=True, exist_ok=True)
            shutil.copy2(python_license, licenses / 'Python' / name)
    # Detect a changed source tree before calling this a concrete build of that revision.
    if any(digest(root / path) != value for path, value in source_files.items()):
        raise RuntimeError('Source changed during the build; build again from the updated tree')
    manifest = {p.relative_to(app).as_posix(): dict(bytes=p.stat().st_size, sha256=digest(p))
                for p in sorted(app.rglob('*')) if p.is_file()}
    (app / 'package_manifest.json').write_text(json.dumps(dict(schema=1, files=manifest), ensure_ascii=False, indent=2),
                                              encoding='utf-8')
    print(json.dumps(dict(application=str(app / 'LumaScanner.exe'), build_log=str(work / 'build.log'),
                          source_sha256=source_digest, file_count=len(manifest)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
