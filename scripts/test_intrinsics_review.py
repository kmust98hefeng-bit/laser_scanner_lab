"""Frozen calibration statistics remain separate from display and source relocation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.intrinsics_review import load_intrinsics_review, read_review_image, export_review_csv
from scanner_app.intrinsics_review_dialog import IntrinsicsReviewDialog


class IntrinsicsReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        images = []
        for index in range(4):
            path = self.root / f'image_{index}.png'
            path.write_bytes(cv2.imencode('.png', np.full((12, 16), index * 40, np.uint8))[1].tobytes())
            images.append(dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        self.report = dict(model='OpenCV pinhole + Brown distortion', image_size=[16, 12],
                           camera_matrix=[[20, 0, 8], [0, 20, 6], [0, 0, 1]], distortion=[0] * 5,
                           source='hardware', serial='test-camera', used_images=images[:2], per_image_rms_px=[2., 10.],
                           holdout=dict(selected=1, evaluated=1, images=[dict(images[2], rms_reprojection_px=.2)]),
                           rejected_images=[dict(images[3], role='fit', reason='target_not_detected')])
        self.path = self.root / 'intrinsics.json'
        self.write_report()

    def write_report(self):
        self.path.write_text(json.dumps(self.report), encoding='utf-8')

    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(predicate())

    def test_statistics_and_source_integrity_and_relocation(self):
        review = load_intrinsics_review(self.path)
        self.assertEqual([r['role'] for r in review['rows']], ['fit', 'fit', 'holdout', 'fit'])
        self.assertIsNone(review['rows'][3]['rms_px'])
        image = self.root / 'image_1.png'
        moved = self.root / 'relocated.png'; image.rename(moved)
        with self.assertRaisesRegex(ValueError, '找不到'):
            read_review_image(review, 1)
        value = read_review_image(review, 1, moved)
        self.assertEqual(int(value['gray'][0, 0]), 40)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            read_review_image(review, 1, self.root / 'image_2.png')
        self.assertEqual(review['rows'][1]['path'], 'image_1.png')

    def test_rejects_inconsistent_counts_duplicates_and_nonfinite_errors(self):
        original = json.loads(json.dumps(self.report))
        variants = [dict(per_image_rms_px=[float('nan'), 1]), dict(per_image_rms_px=[1]),
                    dict(holdout=dict(selected=2, evaluated=1, images=original['holdout']['images'])),
                    dict(used_images=[original['used_images'][0]] * 2)]
        for variant in variants:
            self.report = {**original, **variant}; self.write_report()
            with self.assertRaises(ValueError):
                load_intrinsics_review(self.path)
        self.report = dict(original); self.report.pop('holdout'); self.write_report()
        self.assertFalse(load_intrinsics_review(self.path)['has_holdout_statistics'])

    def test_csv_is_atomic_and_does_not_reclassify_or_edit_report(self):
        self.report['rejected_images'][0]['reason'] = '=1+1'
        self.write_report(); before = self.path.read_bytes()
        review = load_intrinsics_review(self.path)
        output = self.root / 'rows.csv'; export_review_csv(review, output)
        with output.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[2]['role'], 'holdout')
        self.assertEqual(rows[3]['rms_px'], '')
        self.assertEqual(rows[3]['reason'], "'=1+1")
        saved = output.read_bytes()
        with patch('scanner_app.intrinsics_review.os.replace', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                export_review_csv(review, output)
        self.assertEqual(output.read_bytes(), saved)
        self.assertEqual(self.path.read_bytes(), before)
        with self.assertRaises(ValueError):
            export_review_csv(review, self.path)
        self.assertEqual(sorted(p.name for p in self.root.glob('.rows.csv*')), [])

    def test_dialog_sort_filter_and_missing_images_preserve_row_identity(self):
        review = load_intrinsics_review(self.path)
        dialog = IntrinsicsReviewDialog(review); dialog.show()
        try:
            self.wait_for(lambda: dialog.worker is None)
            # Sorting is numeric; selecting the original index works after rows move.
            visible = next(i for i in range(dialog.table.rowCount()) if dialog.table.item(i, 0).data(256) == 1)
            other = next(i for i in range(dialog.table.rowCount()) if dialog.table.item(i, 0).data(256) == 0)
            self.assertLess(visible, other)
            dialog.table.selectRow(visible)
            self.wait_for(lambda: dialog.worker is None)
            self.assertEqual(int(dialog.view.gray[0, 0]), 40)
            dialog.filter.setCurrentIndex(2)
            self.wait_for(lambda: dialog.worker is None)
            self.assertEqual(dialog.selected_index(), 2)
            self.assertEqual(int(dialog.view.gray[0, 0]), 80)
            (self.root / 'image_2.png').unlink()
            dialog.select_image(); self.wait_for(lambda: dialog.worker is None)
            self.assertIn('未载入', dialog.status.text()); self.assertIsNone(dialog.view.gray)
            dialog.search.setText('does-not-exist')
            self.assertIsNone(dialog.selected_index()); self.assertIsNone(dialog.view.gray)
        finally:
            dialog.reject(); self.wait_for(lambda: dialog.worker is None); dialog.deleteLater(); self.app.processEvents()

    def test_close_waits_for_reader_and_discards_late_frame(self):
        entered, release = threading.Event(), threading.Event()
        def read(*args, **kwargs):
            entered.set(); release.wait(3)
            return dict(gray=np.zeros((12, 16), np.uint8), path='late')
        with patch('scanner_app.intrinsics_review_dialog.read_review_image', side_effect=read):
            dialog = IntrinsicsReviewDialog(load_intrinsics_review(self.path)); dialog.show()
            try:
                self.assertTrue(entered.wait(2))
                dialog.reject(); self.assertIsNotNone(dialog.worker)
                release.set(); self.wait_for(lambda: dialog.worker is None)
                self.assertIsNone(dialog.view.gray); self.assertFalse(dialog.isVisible())
            finally:
                release.set(); dialog.reject(); self.wait_for(lambda: dialog.worker is None)
                dialog.deleteLater(); self.app.processEvents()

    def test_fast_selection_only_displays_latest_requested_image(self):
        entered, release = threading.Event(), threading.Event()
        def read(review, index, replacement=None, **kwargs):
            if index == 1:
                entered.set(); release.wait(3)
            return dict(gray=np.full((12, 16), index * 40, np.uint8), path=str(index))
        with patch('scanner_app.intrinsics_review_dialog.read_review_image', side_effect=read):
            dialog = IntrinsicsReviewDialog(load_intrinsics_review(self.path)); dialog.show()
            try:
                self.assertTrue(entered.wait(2))
                dialog.filter.setCurrentIndex(2)
                release.set(); self.wait_for(lambda: dialog.worker is None and dialog.pending is None)
                self.assertEqual(dialog.selected_index(), 2)
                self.assertEqual(int(dialog.view.gray[0, 0]), 80)
            finally:
                release.set(); dialog.reject(); self.wait_for(lambda: dialog.worker is None)
                dialog.deleteLater(); self.app.processEvents()

    def test_loaded_report_can_feed_laser_page_and_invalid_load_preserves_it(self):
        from scanner_app.services import CameraWorker, StageWorker
        from scanner_app.window import Workbench
        with patch.object(CameraWorker, 'start'), patch.object(StageWorker, 'start'):
            window = Workbench(False, persist_work=False)
        try:
            with patch('scanner_app.intrinsics_review_dialog.IntrinsicsReviewDialog') as dialog:
                window.show_intrinsics_report(self.path, use_as_current=True)
                dialog.return_value.exec_.assert_called_once()
            self.assertEqual(window.last_calibration['result_path'], str(self.path))
            self.assertTrue(window.use_intrinsics_button.isEnabled())
            window.intrinsics_to_laser()
            self.assertEqual(window.laser_calibration_page.pickers['intrinsics_path'].field.text(), str(self.path))
            window.show_intrinsics_report(self.root / 'missing.json', use_as_current=True)
            self.assertEqual(window.last_calibration['result_path'], str(self.path))
        finally:
            window.close(); window.deleteLater(); self.app.processEvents()


if __name__ == '__main__':
    unittest.main()
