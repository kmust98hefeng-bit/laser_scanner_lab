"""Read-only host network context for MVS camera discovery."""
from PyQt5.QtNetwork import QAbstractSocket, QNetworkInterface


def ethernet_interfaces():
    interfaces = []
    for interface in QNetworkInterface.allInterfaces():
        if interface.type() != QNetworkInterface.Ethernet:
            continue
        flags = interface.flags()
        interfaces.append(dict(
            name=interface.humanReadableName(),
            operational=bool(flags & QNetworkInterface.IsRunning),
            ipv4=[dict(address=entry.ip().toString(), prefix_length=entry.prefixLength())
                  for entry in interface.addressEntries() if entry.ip().protocol() == QAbstractSocket.IPv4Protocol]))
    return interfaces


def discovery_text(result):
    lines = []
    if result.get('completed_utc'):
        lines.append(f'搜索时间 {result["completed_utc"]}')
    if result.get('sdk_path'):
        lines.append(f'MVS SDK {result["sdk_path"]}')
    if result.get('sdk_version_raw') is not None:
        lines.append(f'MVS SDK 版本码 0x{result["sdk_version_raw"]:08X}')
    if result['error']:
        lines.append(f'搜索失败：{result["error"]}')
    else:
        lines.append(f'已发现 {len(result["devices"])} 台相机')
        for device in result['devices']:
            transport = device.get('transport', '').upper()
            lines.append(f'{device["model"]} · {device["serial"]} · {transport}'.rstrip(' ·'))
            if transport == 'GIGE':
                lines.append(f'  相机 IPv4 {device["ip_address"]} · 子网掩码 {device["subnet_mask"]}'
                             f' · MVS 主机接口 {device["host_interface_ip"]}')
    interfaces = result.get('ethernet_interfaces')
    if interfaces is not None:
        lines.extend(('', '本机以太网接口（可能包含虚拟网卡）'))
        if not interfaces:
            lines.append('系统未返回以太网接口。')
        for interface in interfaces:
            state = '运行中' if interface['operational'] else '未运行'
            addresses = '、'.join(f'{item["address"]}/{item["prefix_length"]}' if item['prefix_length'] >= 0
                                  else item['address'] for item in interface['ipv4'])
            lines.append(f'{interface["name"]} · {state} · {addresses or "无 IPv4 地址"}')
        if result['devices'] == []:
            lines.extend(('', 'GigE 相机请核对网线实际接入的接口。若该接口未运行，检查相机供电、网线及端口指示灯。'
                              '接口运行后仍搜不到相机，可在 MVS 中核对设备发现和网卡配置。'))
    if result.get('network_error'):
        lines.append(f'本机接口状态读取失败：{result["network_error"]}')
    return '\n'.join(lines)


def write_discovery_report(path, sdk_path):
    """Run the same discovery command as the workbench, without opening a camera."""
    from PyQt5.QtCore import QCoreApplication, Qt
    from luma_runtime import APP_VERSION
    from .diagnostics import write_diagnostics
    from .services import CameraWorker

    app = QCoreApplication([])
    worker = CameraWorker(None, lambda: {})
    snapshot, errors = {}, []

    def discovered(result):
        snapshot.update(result)
        worker.shutdown()

    def message(level, detail):
        if level == 'error':
            errors.append(detail)

    worker.discovery_completed.connect(discovered, Qt.QueuedConnection)
    worker.message.connect(message, Qt.QueuedConnection)
    worker.finished.connect(app.quit, Qt.QueuedConnection)
    worker.submit('enumerate', sdk_path=sdk_path)
    worker.start()
    app.exec_()
    worker.wait()
    status = 'failed' if errors or not snapshot or snapshot['error'] else (
        'devices_found' if snapshot['devices'] else 'no_devices')
    report = dict(schema_version=1, kind='luma_camera_discovery', application_version=APP_VERSION,
                  status=status, discovery=snapshot, worker_errors=errors)
    write_diagnostics(path, report)
    return 1 if status == 'failed' else 0
