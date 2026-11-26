"""Compare recorded calibration selections without claiming current file integrity."""
import math


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('无效图像身份')
    return value


def metadata_digest(item):
    reference = item.get('capture_metadata')
    if reference is None: return None
    return digest(reference['sha256'])


def report_selection(report):
    """Incomplete older reports remain usable but cannot certify a matching selection."""
    try:
        board = report['board']
        target = board.get('type', 'checkerboard')
        if target == 'checkerboard':
            specification = (target, board['inner_columns'], board['inner_rows'], board['square_mm'])
        elif target == 'symmetric_circle_grid':
            specification = (target, board['columns'], board['rows'], board['pitch_mm'])
        else: return None
        if (any(type(value) is not int or not 3 <= value <= 30 for value in specification[1:3])
                or type(specification[3]) not in (int, float) or not math.isfinite(specification[3])
                or not 0 < specification[3] <= 1000 or report['source'] not in ('demo', 'hardware', 'import')):
            return None
        used, held, rejected = report['used_images'], report['holdout']['images'], report['rejected_images']
        if not all(isinstance(rows, list) for rows in (used, held, rejected)) or not used:
            return None
        images = {}
        for rows, default_role in ((used, 'fit'), (held, 'holdout'), (rejected, None)):
            for item in rows:
                identity = digest(item['sha256'])
                role = default_role or item['role']
                if identity in images or role not in ('fit', 'holdout'): return None
                images[identity] = (role, metadata_digest(item))
        if (type(report['holdout']['selected']) is not int or type(report['holdout']['evaluated']) is not int
                or report['holdout']['selected'] != sum(role == 'holdout' for role, _ in images.values())
                or report['holdout']['evaluated'] != len(held)
                or report.get('rejected_corner_detection', 0) != sum(item.get('reason') == 'target_not_detected' for item in rejected)):
            return None
        serial = report.get('serial')
        if serial is not None and (not isinstance(serial, str) or not serial): return None
        return dict(board=specification, images=images, sources={report['source']}, serials={serial} if serial else set())
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def compare_selection(report, records, holdout, target, columns, rows, pitch):
    if not report: return 'none', '尚无内参报告。'
    if not records: return 'no_dataset', '正在使用已有报告；当前没有可对照的数据集。'
    expected = report_selection(report)
    if expected is None: return 'unknown', '报告缺少完整输入记录，无法确认与当前数据集是否一致。'
    try:
        unique = {digest(record['image_sha256']): record for record in records}
        actual = {key: ('holdout' if key in holdout else 'fit', metadata_digest(record)) for key, record in unique.items()}
        sources = {record.get('source', 'import') for record in records}
        serials = {record['serial'] for record in records if record.get('serial')}
    except (KeyError, ValueError, TypeError):
        return 'unknown', '当前图像身份记录不完整，无法核对与报告的对应关系。'
    differences = []
    if expected['board'] != (target, columns, rows, pitch): differences.append('靶标规格变化')
    if sources != expected['sources'] or serials != expected['serials']: differences.append('相机或来源变化')
    added, removed = actual.keys() - expected['images'].keys(), expected['images'].keys() - actual.keys()
    common = actual.keys() & expected['images'].keys()
    if added: differences.append(f'新增 {len(added)} 张')
    if removed: differences.append(f'移出 {len(removed)} 张')
    roles = sum(actual[key][0] != expected['images'][key][0] for key in common)
    metadata = sum(actual[key][1] != expected['images'][key][1] for key in common)
    if roles: differences.append(f'{roles} 张用途变化')
    if metadata: differences.append(f'{metadata} 张采集元数据变化')
    if set(holdout) - actual.keys(): differences.append('留出分组含未载入图像')
    if differences: return 'changed', '已有报告与当前输入不同：' + '；'.join(differences) + '。'
    return 'matching', '当前输入选择与报告一致；这不包含本次原图文件完整性核对。'
