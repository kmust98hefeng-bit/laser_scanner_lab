"""Resolve captured images relative to the session that contains their manifest."""
from pathlib import Path


def session_image_path(directory, record):
    directory = Path(directory).resolve()
    relative = record.get('image_relative_path')
    if relative is not None:
        if not isinstance(relative, str) or not relative.strip() or Path(relative).anchor:
            raise ValueError('原图备用路径须为会话内相对路径')
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory):
            raise ValueError('relative image fallback escapes its session')
        return path
    filename = record.get('image_path')
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError('原图记录缺少文件路径')
    return (directory / filename).resolve()
