"""Operator-declared illumination associated with a capture request."""


def declared_laser(state, laser_id=None):
    if state == 'off':
        return {'state': 'off', 'source': 'operator'}
    if state != 'on' or not isinstance(laser_id, str) or not laser_id.strip() or len(laser_id.strip()) > 64:
        raise ValueError('开光采集需要填写 1–64 个字符的激光编号')
    return {'state': 'on', 'laser_id': laser_id.strip(), 'source': 'operator'}


def read_declared_laser(record):
    value = record.get('laser_capture')
    if value is None:
        return None
    if not isinstance(value, dict) or value != declared_laser(value.get('state'), value.get('laser_id')):
        raise ValueError('采集记录的激光状态或来源无效')
    return value


def check_laser_frame(record, state, laser_id=None):
    declared = read_declared_laser(record)
    if declared is not None and declared != declared_laser(state, laser_id):
        actual = '关光' if declared['state'] == 'off' else declared['laser_id']
        expected = '关光' if state == 'off' else laser_id
        raise ValueError(f"帧 {record['frame_id']} 标注为 {actual}，所选输入要求 {expected}")


def laser_label(record):
    try:
        value = read_declared_laser(record)
    except ValueError:
        return '激光标注无效'
    if value is None:
        return '激光状态未记录'
    return '关光' if value['state'] == 'off' else value['laser_id']
