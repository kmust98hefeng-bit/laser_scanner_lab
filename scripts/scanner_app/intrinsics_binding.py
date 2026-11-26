"""Display and bind an intrinsics report handed off within the workbench."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QSizePolicy

from .target_views import planar_constraint_text


class IntrinsicsBindingLabel(QLabel):
    def __init__(self, picker):
        super().__init__()
        self.picker = picker
        self.expected_sha256 = None
        self.setWordWrap(True)
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.hide()
        picker.field.textChanged.connect(self.clear_binding)

    def clear_binding(self):
        self.expected_sha256 = None
        self.hide()

    def bind(self, review):
        self.picker.set_path(review['report_path'])
        geometry = planar_constraint_text(review['report'].get('planar_constraints'))
        self.set_binding(review['report_sha256'], '已绑定工作台交接的内参。计算时将复核报告哈希。\n'
                         + (geometry or '此报告未记录求解组的平面几何检查。'))

    def restore(self, digest):
        if digest:
            self.set_binding(digest, '已恢复方案中的内参绑定。检查或求解时将复核报告哈希。')
        else:
            self.clear_binding()

    def set_binding(self, digest, text):
        self.expected_sha256 = digest
        self.setText(text)
        self.setToolTip(self.picker.field.text() + '\nSHA256 ' + digest)
        self.show()
