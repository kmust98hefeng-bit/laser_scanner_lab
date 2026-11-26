"""Fresh target detection for inspection; never changes recorded calibration statistics."""
import numpy as np
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QPainterPath

from .core import detect_board, detect_circle_grid, utc_now
from .stripe_view import StripeView, pen
from .task_control import checkpoint


def target_spec(report):
    board = report.get('board')
    if not isinstance(board, dict): raise ValueError('报告未记录靶标规格，不能重新检测')
    kind = board.get('type', 'checkerboard')
    if kind == 'checkerboard':
        columns, rows, name = board.get('inner_columns'), board.get('inner_rows'), '棋盘格内角点'
    elif kind == 'symmetric_circle_grid':
        columns, rows, name = board.get('columns'), board.get('rows'), '对称圆阵圆心'
    else: raise ValueError('报告中的靶标类型暂不支持重新检测')
    if any(type(value) is not int or not 3 <= value <= 30 for value in (columns, rows)):
        raise ValueError('报告中的靶标行列数无效，不能重新检测')
    return dict(kind=kind, columns=columns, rows=rows, name=name)


def inspect_target(review, index, gray, cancel_event=None):
    spec = target_spec(review['report'])
    checkpoint(cancel_event)
    if gray.ndim != 2 or gray.dtype != np.uint8 or list(gray.shape[::-1]) != review['report']['image_size']:
        raise ValueError('检查图像必须与报告尺寸一致，且为 8 位灰度')
    detector = detect_board if spec['kind'] == 'checkerboard' else detect_circle_grid
    detected = detector(gray, spec['columns'], spec['rows'])
    # OpenCV's native detection call is not interruptible; discard cancelled results on return.
    checkpoint(cancel_event)
    points = np.asarray(detected['corners'], dtype=float).reshape(-1, 2)
    expected = spec['columns'] * spec['rows']
    if detected['found'] and (len(points) != expected or not np.isfinite(points).all()
            or (points < 0).any() or (points[:,0] >= gray.shape[1]).any() or (points[:,1] >= gray.shape[0]).any()):
        raise ValueError('靶标检测返回的特征坐标无效')
    if not detected['found']: points = np.empty((0, 2))
    return dict(**spec, found=bool(detected['found']), points=points.tolist(),
                coverage_pct=float(detected['coverage_pct']) if detected['found'] else 0.,
                checked_utc=utc_now(), report_sha256=review['report_sha256'],
                image_sha256=review['rows'][index]['sha256'],
                note='当前检测器重新检测；不改写报告中的误差、用途或未采用原因。')


class TargetReviewView(StripeView):
    def set_target(self, result):
        for item in self.paths: self.scene().removeItem(item)
        self.paths = []
        if not result['found']: return
        points = np.asarray(result['points']) + .5
        grid = points.reshape(result['rows'], result['columns'], 2)
        path = QPainterPath()
        for line in [*grid, *grid.transpose(1,0,2)]:
            path.moveTo(*line[0])
            for point in line[1:]: path.lineTo(*point)
        self.paths.append(self.scene().addPath(path, pen('#5bbaff', .8)))
        crosses = QPainterPath()
        for x,y in points:
            crosses.moveTo(x-2,y); crosses.lineTo(x+2,y)
            crosses.moveTo(x,y-2); crosses.lineTo(x,y+2)
        self.paths.append(self.scene().addPath(crosses, pen('#50e3b2', 1.5)))
        x,y = points[0]
        self.paths.append(self.scene().addEllipse(QRectF(x-4,y-4,8,8), pen('#ffc778',2)))
        self.show_overlay(self.overlay_visible)
