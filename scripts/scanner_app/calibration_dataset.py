"""Fast, record-only readiness; solving still verifies original bytes and targets."""

from .camera_window import require_full_window


def dataset_compatibility(records):
    if not records:
        return dict(compatible=True, text='尚未加入标定原图。')
    sources = {record.get('source', 'import') for record in records}
    serials = {record.get('serial') for record in records if record.get('serial')}
    sizes = {(r['width'], r['height']) for r in records
             if type(r.get('width')) is int and type(r.get('height')) is int
             and r['width'] > 0 and r['height'] > 0}
    unknown_size = sum(type(r.get('width')) is not int or type(r.get('height')) is not int
                       or r['width'] <= 0 or r['height'] <= 0 for r in records)
    problems = []
    if len(sources) > 1:
        problems.append('演示、硬件或外部导入来源混用')
    if len(serials) > 1:
        problems.append(f'来自 {len(serials)} 台不同相机')
    if any(r.get('source') == 'hardware' and (not isinstance(r.get('serial'), str) or not r['serial'].strip()) for r in records):
        problems.append('硬件图像缺少相机序列号')
    if len(sizes) > 1:
        problems.append(f'混有 {len(sizes)} 种图像分辨率')
    for record in records:
        try:
            require_full_window(record, (record.get('width'), record.get('height')))
        except ValueError:
            problems.append('含裁剪图像或无效的相机窗口记录')
            break
    if problems:
        return dict(compatible=False, text='暂不能求解：' + '；'.join(problems) + '。请按来源、相机和分辨率整理，移出操作可撤销。')
    return dict(compatible=True, text=('部分图像未记录尺寸，求解时核验原图。' if unknown_size else
                                      '数据集记录一致；原图完整性和靶标角点仍需在求解时核验。'))
