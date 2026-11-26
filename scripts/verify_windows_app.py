"""Verify a built folder, then start demo pages using only the Windows system PATH."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from build_windows_app import digest
from luma_runtime import resource_root


def verify_camera_discovery(app, output, data, environment, sdk_dir):
    cases = []
    for label, directory in (('installed_sdk', sdk_dir), ('missing_sdk', output / 'missing_mvs_import')):
        path = output / f'camera_{label}.json'
        command = [str(app / 'LumaScanner.exe'), '--camera-discovery-report', str(path),
                   '--data-dir', str(data), '--mvs-sdk-dir', str(directory)]
        completed = subprocess.run(command, cwd=output, env=environment,
                                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
        value = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        discovery, status = value.get('discovery', {}), value.get('status')
        identified = value.get('kind') == 'luma_camera_discovery' and discovery.get('source') == 'hardware'
        if label == 'installed_sdk':
            passed = (identified and completed.returncode == 0 and status in ('no_devices', 'devices_found')
                      and isinstance(discovery.get('devices'), list) and not discovery.get('error')
                      and status == ('devices_found' if discovery['devices'] else 'no_devices')
                      and type(discovery.get('sdk_version_raw')) is int and discovery['sdk_version_raw'] > 0)
        else:
            passed = (identified and completed.returncode == 1 and status == 'failed'
                      and discovery.get('devices') is None and 'MvImport not found' in (discovery.get('error') or ''))
        cases.append(dict(case=label, returncode=completed.returncode, status=status, passed=passed,
                          report=str(path) if path.is_file() else None))
    return cases


def verify_files(app):
    manifest = json.loads((app / 'package_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 1 or not isinstance(manifest.get('files'), dict):
        raise ValueError('Package manifest format is invalid')
    actual = {p.relative_to(app).as_posix() for p in app.rglob('*') if p.is_file()
              and p != app / 'package_manifest.json'}
    if actual != set(manifest['files']):
        raise ValueError('Package file inventory changed')
    for relative, expected in manifest['files'].items():
        path = (app / relative).resolve()
        if not path.is_relative_to(app) or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Package file verification failed: ' + relative)
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app_directory', type=Path)
    parser.add_argument('--mvs-sdk-dir', type=Path, help='Also check actual MVS enumeration and missing-SDK diagnostics')
    args = parser.parse_args()
    app = args.app_directory.resolve()
    count = verify_files(app)
    root = resource_root()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid4().hex[:8]
    output = root / 'results' / 'release_smoke' / stamp
    output.mkdir(parents=True)
    data = output / 'data'
    (data / 'configs').mkdir(parents=True)
    existing_guard = b'{"locked":true,"reason":"existing user configuration"}'
    (data / 'configs' / 'turntable_motion_guard.json').write_bytes(existing_guard)
    (data / 'captures').mkdir()
    (data / 'captures' / 'preserved_raw.bin').write_bytes(b'existing acquisition')
    environment = dict(os.environ, PATH=str(Path(os.environ['SystemRoot']) / 'System32'))
    environment.pop('PYTHONPATH', None)
    environment.pop('PYTHONHOME', None)
    results = []
    pages = ('workspace', 'calibration', 'reconstruction', 'scan', 'stereo')
    for page in pages:
        image = output / (page + '.png')
        command = [str(app / 'LumaScanner.exe'), '--demo', '--page', page,
                   '--data-dir', str(data), '--screenshot', str(image)]
        completed = subprocess.run(command, cwd=output, env=environment,
                                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
        ok = completed.returncode == 0 and image.is_file() and image.stat().st_size > 1000
        results.append(dict(page=page, returncode=completed.returncode, passed=ok,
                            screenshot=str(image), screenshot_sha256=digest(image) if image.exists() else None))
        if not ok:
            break
    discovery = verify_camera_discovery(app, output, data, environment, args.mvs_sdk_dir.resolve()) if args.mvs_sdk_dir else []
    preserved = ((data / 'configs' / 'turntable_motion_guard.json').read_bytes() == existing_guard
                 and (data / 'captures' / 'preserved_raw.bin').read_bytes() == b'existing acquisition')
    final_count = verify_files(app)
    report = dict(schema=1, created_utc=datetime.now(timezone.utc).isoformat(), application=str(app / 'LumaScanner.exe'),
                  executable_sha256=digest(app / 'LumaScanner.exe'), package_files=count,
                  status='passed' if len(results) == len(pages) and all(r['passed'] for r in results + discovery) and preserved else 'failed',
                  external_python_on_path=False, demo_only=not discovery, existing_data_preserved=preserved,
                  package_unchanged=final_count == count, pages=results)
    if discovery:
        report['camera_discovery'] = discovery
    path = output / 'report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status=report['status'], report=str(path)), ensure_ascii=False))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
