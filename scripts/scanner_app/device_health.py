"""User-facing connection guidance; never treats missing feedback as a stop."""


def stage_connection_issue(error):
    detail = str(error or '')
    lower = detail.lower()
    if any(value in lower for value in ('permissionerror', 'access is denied', 'access denied', '拒绝访问')):
        code = 'port_access_denied'
        title = '串口无法打开'
        guidance = '检查是否有其他工作台或调试助手占用串口；在占用程序中确认设备状态后释放连接，再重试。'
    elif 'no complete crc-valid reply' in lower or 'timeout' in lower or 'timed out' in lower:
        code = 'reply_missing'
        title = '未收到有效设备回复'
        guidance = '检查驱动器电源、USB/RS-485 连接及站号 1、9600、8N2；恢复后点击“读取状态”。'
    elif any(value in lower for value in ('filenotfounderror', 'cannot find', '找不到', 'does not exist')):
        code = 'port_missing'
        title = '串口不可用'
        guidance = '检查 USB 转接器是否连接，刷新串口列表并重新选择设备。'
    else:
        code = 'communication_failed'
        title = '设备通信未确认'
        guidance = '核对设备连接与面板状态，查看诊断中的原始错误后重试读取。'
    return dict(code=code, title=title, guidance=guidance, detail=detail)


def stage_connection_text(state):
    issue = state.get('connection_issue') or stage_connection_issue(state.get('error'))
    stamp = state.get('last_feedback_utc')
    suffix = f'最后有效反馈：{stamp}。' if stamp else '尚无有效反馈。'
    return f"{issue['title']}。速度、报警及使能状态待确认。\n{issue['guidance']}\n{suffix}"
