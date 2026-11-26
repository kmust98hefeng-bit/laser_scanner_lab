"""Identify near-identical target projections at native image resolution."""
from collections import defaultdict
import math

import cv2
import numpy as np


MAX_CORNER_DELTA_PX = 0.5
MIN_FIT_VIEWS = 8
# Advisory only. Raw corner noise and unmodelled distortion can inflate this measure.
WEAK_FIFTH_STRENGTH = 0.001


def planar_constraints(grid, points, image_size):
    """Return an orthonormal basis for a view's two Zhang homography constraints."""
    size = np.asarray(image_size, dtype=float)
    pixels = (np.asarray(points).reshape(-1, 2) - (size - 1) / 2) / max(size)
    try:
        homography, _ = cv2.findHomography(grid, pixels, method=0)
    except cv2.error:
        return None
    if homography is None or not np.isfinite(homography).all():
        return None
    a, b = homography[:, :2].T
    cross = (np.outer(a, b) + np.outer(b, a)) / 2
    difference = np.outer(a, a) - np.outer(b, b)
    # Vectorize symmetric matrices in a basis with the Frobenius inner product.
    symmetric = np.stack((cross, difference))
    diagonal = symmetric[:, (0, 1, 2), (0, 1, 2)]
    off_diagonal = symmetric[:, (0, 0, 1), (1, 2, 2)] * np.sqrt(2)
    _, strengths, basis = np.linalg.svd(np.column_stack((diagonal, off_diagonal)), full_matrices=False)
    if strengths[0] == 0 or strengths[1] <= strengths[0] * 1e-12:
        return None
    return basis


def planar_constraint_summary(views, columns, rows, cancel_event=None):
    """Describe the geometry of fitting views without estimating camera parameters."""
    from .task_control import checkpoint

    sizes = {tuple(size) for _, size in views}
    result = dict(method='normalized_planar_homography_constraints', views=len(views),
                  evaluated_views=0, relative_singular_values=[], fifth_relative_strength=None,
                  advisory_weak_below=WEAK_FIFTH_STRENGTH)
    if len(sizes) > 1:
        return dict(result, status='mixed_image_sizes')
    grid = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2).astype(np.float64)
    blocks = []
    for points, size in views:
        checkpoint(cancel_event)
        basis = planar_constraints(grid, points, size)
        if basis is not None:
            blocks.append(basis)
    result['evaluated_views'] = len(blocks)
    if blocks:
        values = np.linalg.svd(np.vstack(blocks), compute_uv=False)
        result['relative_singular_values'] = (values / values[0]).tolist()
    if len(blocks) < 3:
        return dict(result, status='insufficient_views')
    fifth = result['relative_singular_values'][4]
    return dict(result, status='weak' if fifth < WEAK_FIFTH_STRENGTH else 'evaluated', fifth_relative_strength=fifth)


def planar_constraint_text(result):
    if result is None:
        return ''
    invalid = '报告中的平面几何约束统计格式无效。'
    if not isinstance(result, dict):
        return invalid
    status = result.get('status')
    total, evaluated = result.get('views'), result.get('evaluated_views')
    if type(total) is not int or type(evaluated) is not int or not 0 <= evaluated <= total:
        return invalid
    if status == 'mixed_image_sizes':
        return '求解组分辨率不一致，无法比较平面几何约束。'
    if status == 'insufficient_views':
        return f'可分析平面约束的求解视图 {evaluated}/{total} 个，至少需要 3 个才可比较。'
    strength = result.get('fifth_relative_strength')
    if status not in ('weak', 'evaluated') or type(strength) not in (int, float) or not 0 <= strength <= 1:
        return invalid
    detail = f'求解组平面约束第 5／第 1 奇异值比 {strength:.3g}（{evaluated}/{total} 个视图）。'
    if status == 'weak':
        return detail + ' 约束偏弱，请补充靶标平面朝向明显不同的图像。'
    return detail + ' 该指标用于采集复核，精度需独立验证。'


def grid_orientations(grid):
    variants = (grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1])
    if grid.shape[0] == grid.shape[1]:
        variants += tuple(item.transpose(1, 0, 2) for item in variants)
    return variants


class TargetViewIndex:
    def __init__(self, columns, rows):
        self.columns, self.rows = columns, rows
        self.cells = defaultdict(list)

    def match_or_add(self, points, image_key, identity):
        """Return the identity of a prior representative, or record this view."""
        grid = np.asarray(points, dtype=np.float64).reshape(self.rows, self.columns, 2)
        if not np.isfinite(grid).all():
            raise ValueError('靶标特征坐标无效')
        x, y = map(math.floor, grid.mean(axis=(0, 1)))
        orientations = grid_orientations(grid)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for reference, reference_id in self.cells.get((image_key, x + dx, y + dy), ()):
                    for oriented in orientations:
                        delta = oriented - reference
                        if np.max(np.sum(delta * delta, axis=2)) <= MAX_CORNER_DELTA_PX ** 2:
                            return reference_id
        self.cells[image_key, x, y].append((grid, identity))
        return None
