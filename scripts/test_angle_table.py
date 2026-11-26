"""Measured-angle exchange preserves identity, precision and existing operator input."""
import csv
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.angle_table import FIELDS, parse_angles, read_angles, write_angles
from scanner_app.axis_calibration_page import AxisCalibrationPage


class AngleTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name); self.path = self.root / 'angles.csv'
        self.records = {f'f{i}': dict(frame_id=f'f{i}', image_sha256=str(i) * 64, image_path=f'/image_{i}.png') for i in range(4)}
        self.rows = {key: dict(angle_text=angle, role='holdout' if i == 3 else 'train')
                     for i, (key, angle) in enumerate(zip(self.records, ['-0.000', '30.123456789012345678', '6e1', '90']))}

    def payload(self, rows, fields=None):
        stream = io.StringIO(newline=''); writer = csv.writer(stream)
        writer.writerow(fields or FIELDS); writer.writerows(rows)
        return stream.getvalue().encode('utf-8-sig')

    def cells(self):
        return [[key, record['image_sha256'], self.rows[key]['angle_text']] for key, record in self.records.items()]

    def test_reordered_rows_roundtrip_preserves_decimal_text_and_roles(self):
        write_angles(self.path, self.records, self.rows, include_roles=True)
        self.assertEqual(read_angles(self.path, self.records), self.rows)
        self.assertEqual(list(parse_angles(self.payload(list(reversed(self.cells()))), self.records)), list(reversed(self.records)))
        self.assertTrue(self.path.read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_rejects_bad_header_identity_duplicates_missing_nonfinite_and_encoding(self):
        original = self.cells()
        cases = [self.payload(original, FIELDS[:2] + [FIELDS[0]]), self.payload(original[:-1]),
                 self.payload(original + original[:1]), b'\xff\xfe\x00', self.payload(original, ['wrong'] * 3)]
        for column, value in [(0, 'other'), (1, 'f' * 64), (2, 'nan'), (2, 'inf'), (2, ''), (2, 'not a number')]:
            rows = [list(row) for row in original]; rows[-1][column] = value
            cases.append(self.payload(rows))
        cases.append(self.payload(original, FIELDS + ['role']))
        for payload in cases:
            with self.subTest(payload=payload[:100]), self.assertRaises(ValueError):
                parse_angles(payload, self.records)
        with patch('scanner_app.angle_table.MAX_BYTES', 10), self.assertRaises(ValueError):
            parse_angles(self.payload(original), self.records)

    def test_blank_template_can_be_exported_but_cannot_be_applied(self):
        rows = {key: dict(angle_text='', role='train') for key in self.records}
        write_angles(self.path, self.records, rows, include_roles=True)
        self.assertEqual(parse_angles(self.path.read_bytes(), self.records, allow_blank=True), rows)
        with self.assertRaises(ValueError): read_angles(self.path, self.records)

    def test_failed_publication_and_invalid_draft_preserve_existing_file(self):
        self.path.write_bytes(b'previous angle evidence')
        with patch('scanner_app.angle_table.os.replace', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError): write_angles(self.path, self.records, self.rows, overwrite=True)
        self.assertEqual(self.path.read_bytes(), b'previous angle evidence')
        self.assertEqual(list(self.root.glob('.angles_*')), [])
        with self.assertRaises(FileExistsError): write_angles(self.path, self.records, self.rows)
        self.rows['f0']['angle_text'] = 'NaN'
        with self.assertRaises(ValueError): write_angles(self.path, self.records, self.rows, overwrite=True)
        self.assertEqual(self.path.read_bytes(), b'previous angle evidence')

    def page(self):
        page = AxisCalibrationPage(); self.addCleanup(page.deleteLater)
        page.records = self.records; page.manifest.set_path(self.root / 'manifest.jsonl')
        page.loaded_manifest = page.manifest.field.text()
        page.populate_table([dict(angle_text='', role='holdout') for _ in self.records])
        return page

    def test_axis_import_undo_and_failure_are_atomic(self):
        page = self.page(); before = page.angle_rows()
        write_angles(self.path, self.records, self.rows, include_roles=True)
        self.assertTrue(page.import_angles_path(self.path)); self.assertEqual(page.angle_rows(), self.rows)
        page.undo_angles_button.click(); self.assertEqual(page.angle_rows(), before)
        broken = self.cells(); broken[-1][1] = 'a' * 64
        self.path.write_bytes(self.payload(broken))
        self.assertFalse(page.import_angles_path(self.path)); self.assertEqual(page.angle_rows(), before)
        self.assertIn('第 5 行', page.status.text())

    def test_axis_common_table_preserves_roles_and_manual_edit_survives_undo(self):
        page = self.page(); self.path.write_bytes(self.payload(self.cells()))
        self.assertTrue(page.import_angles_path(self.path))
        self.assertTrue(all(row['role'] == 'holdout' for row in page.angle_rows().values()))
        page.table.item(0, 1).setText('123.456')
        page.undo_angles_button.click()
        self.assertEqual(page.table.item(0, 1).text(), '123.456')
        self.assertIn('手动修改', page.status.text())
        page.manifest.set_path(self.root / 'different.jsonl')
        self.assertFalse(page.import_angles_button.isEnabled())
        self.assertFalse(page.import_angles_path(self.path))
        page.manifest.set_path(page.loaded_manifest); page.set_closing()
        self.assertFalse(page.export_angles_button.isEnabled())

    def test_geometry_dialog_uses_same_precision_and_atomic_export(self):
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        with patch('scanner_app.rotary_geometry_dialog._load_manifest', return_value=(self.records, 'a' * 64)):
            dialog = RotaryGeometryDialog(self.root / 'manifest.jsonl')
        self.addCleanup(dialog.deleteLater)
        self.path.write_bytes(self.payload(list(reversed(self.cells()))))
        with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getOpenFileName', return_value=(str(self.path), '')):
            dialog.import_angles()
        self.assertEqual(dialog.table.item(1, 2).text(), self.rows['f1']['angle_text'])
        previous = self.path.read_bytes()
        with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getSaveFileName', return_value=(str(self.path), '')):
            with patch('scanner_app.angle_table.os.replace', side_effect=OSError('disk failure')):
                dialog.export_angles_template()
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertIn('已有文件保持不变', dialog.status.text())
        broken = self.cells(); broken[-1][2] = 'nan'; self.path.write_bytes(self.payload(broken))
        with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getOpenFileName', return_value=(str(self.path), '')):
            dialog.import_angles()
        self.assertEqual(dialog.table.item(1, 2).text(), self.rows['f1']['angle_text'])


if __name__ == '__main__': unittest.main()
