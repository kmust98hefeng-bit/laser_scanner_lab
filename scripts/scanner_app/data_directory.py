"""Inspect a prospective data root without creating or migrating user data."""
from pathlib import Path
from .storage_capacity import capacity_snapshot
from .task_control import checkpoint


def inspect_data_directory(value, cancel_event=None):
    path = Path(value).expanduser()
    if not str(value).strip() or not path.is_absolute():
        raise ValueError('请输入绝对路径或点击选择目录')
    root = path.resolve()
    checkpoint(cancel_event)
    if root.exists() and not root.is_dir(): raise ValueError('数据路径已存在，但不是文件夹')
    folders = ('captures', 'results', 'configs', 'captures/workbench', 'results/calibration',
               'results/reconstruction', 'results/workbench', 'results/workbench/recovery')
    for name in folders:
        checkpoint(cancel_event)
        target = root / name
        if target.exists() and not target.is_dir():
            raise ValueError(f'{name} 已存在且不是文件夹，请选择其他数据目录')
    locations = {key: str(root / relative) for key, relative in dict(captures='captures/workbench',
        results='results', calibration='results/calibration', reconstruction='results/reconstruction',
        recovery='results/workbench/recovery', configs='configs').items()}
    capacity = capacity_snapshot(root, 0)
    checkpoint(cancel_event)
    return dict(root=str(root), exists=root.is_dir(), locations=locations, capacity=capacity,
                write_access_verified=False)
