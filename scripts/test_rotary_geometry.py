"""Independent known-point checks for output-angle registration."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scanner_app.core import SessionStore
from scanner_app.reconstruction import _load_manifest, _pose_transforms
from scanner_app.rotary_geometry import rotary_transforms, save_rotary_geometry


class GeometryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        store = SessionStore(self.root / 'captures')
        self.records = []
        for i in range(3):
            self.records.append(store.save(np.full((12, 16), i, np.uint8),
                                           {'source': 'hardware', 'serial': 'CAM-1'},
                                           {'angle_deg': 999, 'speed_rpm': 100}))
        self.manifest = store.directory / 'manifest.jsonl'
        self.output = self.root / 'geometry'
        self.values = dict(point_mm=[10, -20, 300], direction=[0, 0, 5], reference_deg=90,
                           angles_deg={record['frame_id']: angle for record, angle in zip(self.records, [90, 180, -90])},
                           measurement_note='Independent axis and table-angle measurements', output_root=self.output)

    def test_offset_axis_and_nonzero_reference_align_same_material_point(self):
        # A point 4 mm from the Z axis at reference 90 degrees is observed at
        # three analytically known quarter-turn positions around (10,-20).
        matrices, axis = rotary_transforms([10, -20, 300], [0, 0, 5], [90, 180, -90], 90)
        observed = [[14, -20, 303], [10, -16, 303], [6, -20, 303]]
        for matrix, point in zip(matrices, observed):
            np.testing.assert_allclose(np.asarray(matrix) @ [*point, 1], [14, -20, 303, 1], atol=1e-12)
        self.assertEqual(axis, [0, 0, 1])
        # Tilted axis: +120 degrees about (1,1,1) maps (1,0,0) to (0,1,0).
        matrices, _ = rotary_transforms([10, 20, 30], [1, 1, 1], [120], 0)
        np.testing.assert_allclose(np.asarray(matrices[0]) @ [10, 21, 30, 1], [11, 20, 30, 1], atol=1e-12)
        wrapped, _ = rotary_transforms([10, 20, 30], [1, 1, 1], [-240], 0)
        np.testing.assert_allclose(wrapped, matrices, atol=1e-12)

    def test_saved_geometry_binds_measurements_to_original_frames(self):
        original = self.manifest.read_bytes()
        path = save_rotary_geometry(self.manifest, **self.values)
        geometry = json.loads(Path(path).read_text(encoding='utf-8'))
        records, digest = _load_manifest(self.manifest)
        transforms, source = _pose_transforms(geometry, records, 'hardware')
        self.assertEqual(source, 'independent_measurement')
        self.assertEqual(len(transforms), 3)
        self.assertEqual(geometry['rotary_measurement']['manifest_sha256'], digest)
        self.assertEqual([pose['measured_output_deg'] for pose in geometry['poses']], [90, 180, -90])
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertNotEqual(save_rotary_geometry(self.manifest, **self.values), path)

    def test_incomplete_angles_bad_axis_and_changed_manifest_create_no_output(self):
        for changes in ({'direction': [0, 0, 0]}, {'point_mm': [0, float('nan'), 0]},
                        {'reference_deg': float('inf')}, {'measurement_note': ''}, {'angles_deg': {}},
                        {'expected_manifest_sha256': 'outdated'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                save_rotary_geometry(self.manifest, **{**self.values, **changes})
        self.assertFalse(self.output.exists())

    def test_dialog_requires_explicit_values_and_saves_usable_geometry(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication, QTableWidgetItem
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        app = QApplication.instance() or QApplication([])
        with patch('scanner_app.rotary_geometry.ROOT', self.root):
            dialog = RotaryGeometryDialog(self.manifest)
            try:
                csv_path = self.root / 'angles.csv'
                with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getSaveFileName',
                           return_value=(str(csv_path), 'CSV')):
                    dialog.export_angles_template()
                content = csv_path.read_text(encoding='utf-8-sig')
                self.assertIn('measured_output_deg', content)
                dialog.save_button.click()
                self.assertIsNone(dialog.result_path)
                dialog.point.setText('10, -20, 300')
                dialog.direction.setText('0, 0, 5')
                dialog.reference.setText('90')
                dialog.measurement.setText('外部测量记录')
                for row, angle in enumerate([90, 180, -90]):
                    dialog.table.setItem(row, 2, QTableWidgetItem(str(angle)))
                # An incomplete import must preserve all existing measurements.
                with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getOpenFileName',
                           return_value=(str(csv_path), 'CSV')):
                    dialog.import_angles()
                self.assertEqual([dialog.table.item(row, 2).text() for row in range(3)], ['90', '180', '-90'])
                dialog.save_button.click()
                self.assertTrue(Path(dialog.result_path).is_file())
                self.assertEqual(dialog.result(), dialog.Accepted)
            finally:
                dialog.close()
                app.processEvents()
