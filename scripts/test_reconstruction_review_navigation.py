"""Large reconstruction lists and cancellable source inspection; no hardware."""
from copy import deepcopy
from pathlib import Path
from threading import Event
import hashlib
import time
from unittest.mock import patch
import numpy as np

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QDialog, QPushButton
from scanner_app.reconstruction_review import inspect_frame
from scanner_app.reconstruction_review_dialog import ReconstructionReviewDialog
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.cloud_io import load_result
from test_reconstruction_review import ReviewFixture
from PyQt5.QtWidgets import QApplication


class ReviewNavigationTests(ReviewFixture):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def wait(self, predicate):
        end = time.monotonic()+5
        while not predicate() and time.monotonic()<end:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(predicate())

    def close(self, dialog):
        dialog.reject(); self.wait(lambda: dialog.worker is None)
        dialog.deleteLater(); self.app.processEvents()

    def many(self, count):
        report=deepcopy(self.report)
        report['frames']=[dict(report['frames'][0], frame_id=f'frame_{i:06}') for i in range(count)]
        report['accepted_frames']=count; report['rejected_frames']=0
        report['vertex_count']=sum(f['vertex_count'] for f in report['frames'])
        return report

    def test_one_hundred_thousand_frames_allocate_only_one_page_and_keep_absolute_indices(self):
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame', side_effect=ValueError('metadata only')):
            dialog=ReconstructionReviewDialog(self.many(100000))
            try:
                self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.table.rowCount(),200)
                self.assertEqual(dialog.page_number.maximum(),500)
                self.assertEqual(dialog.selected_index(),0)
                dialog.page_number.setValue(500)
                self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.table.item(0,0).text(),'99801')
                self.assertEqual(dialog.selected_index(),99800)
                self.assertFalse(dialog.next_button.isEnabled())
                dialog.table.selectRow(199)
                self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.selected_index(),99999)
                self.assertEqual(dialog.table.item(199,0).toolTip().splitlines()[0],'frame_099999')
            finally:self.close(dialog)

    def test_filter_preserves_selected_identity_and_empty_filter_clears_previous_view(self):
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame', side_effect=ValueError('metadata only')):
            dialog=ReconstructionReviewDialog(self.many(405))
            try:
                self.wait(lambda: dialog.worker is None)
                dialog.page_number.setValue(3);self.wait(lambda: dialog.worker is None)
                dialog.table.selectRow(4);self.wait(lambda: dialog.worker is None)
                dialog.search.setText('frame_00040')
                self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.selected_index(),404);self.assertEqual(dialog.page_number.value(),1)
                self.assertEqual(dialog.table.rowCount(),5)
                dialog.search.clear();self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.selected_index(),404);self.assertEqual(dialog.page_number.value(),3)
                dialog.filter.setCurrentIndex(1);self.wait(lambda: dialog.worker is None)
                self.assertIsNone(dialog.selected_index());self.assertIsNone(dialog.payload)
                self.assertEqual(dialog.table.rowCount(),0);self.assertFalse(dialog.reload_button.isEnabled())
                self.assertIn('没有符合',dialog.status.text())
                dialog.filter.setCurrentIndex(0);self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.selected_index(),0)
            finally:self.close(dialog)

    def test_original_vertex_jumps_to_correct_frame_across_empty_frames_and_pages(self):
        report = self.many(405)
        count = report['frames'][0]['vertex_count']
        report['frames'][200].update(vertex_count=0, status='no_valid_points',
                                    invalid_intersections=report['frames'][200]['stripe_points'],
                                    invalid_reference_points=0)
        report.update(accepted_frames=404, rejected_frames=1, vertex_count=404 * count)
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame', side_effect=ValueError('metadata only')):
            dialog = ReconstructionReviewDialog(report)
            try:
                dialog.search.setText('frame_000000')
                dialog.vertex_number.setValue(200 * count)
                dialog.vertex_jump.click()
                self.wait(lambda: dialog.worker is None)
                self.assertEqual(dialog.selected_index(), 201)
                self.assertEqual(dialog.page_number.value(), 2)
                self.assertEqual(dialog.search.text(), '')
                self.assertIn(f'原始 PLY 顶点 {200 * count}–{201 * count - 1}', dialog.summary.text())
            finally:
                self.close(dialog)

    def test_measurement_opens_exact_source_frames_without_changing_selection(self):
        report, preview = load_result(self.report['result_path'])
        page = ReconstructionPage()
        self.addCleanup(page.close)
        page.show_result(report, preview)
        second = report['frames'][0]['vertex_count']
        measurement = dict(indices=[0, second], points_mm=preview['points'][[0, second]].tolist())
        page.show_measurement(measurement)
        self.assertTrue(page.measure_origin_button.isEnabled())

        def verify_dialog(dialog):
            self.wait(lambda: dialog.worker is None)
            self.assertEqual(dialog.payload['frame_id'], report['frames'][0]['frame_id'])
            self.assertEqual(dialog.payload['vertex_pixel'], tuple(dialog.payload['pixels'][0]))
            self.assertIn('顶点 0', dialog.vertex_info.text())
            button = next(button for button in dialog.findChildren(QPushButton) if button.text() == '定位 B 点')
            button.click()
            self.wait(lambda: dialog.worker is None)
            self.assertEqual(dialog.payload['frame_id'], report['frames'][1]['frame_id'])
            self.assertEqual(dialog.vertex_number.value(), second)
            pixel = dialog.payload['vertex_pixel']
            self.assertEqual(pixel, tuple(dialog.payload['pixels'][0]))
            self.assertIn(f'顶点 {second}', dialog.vertex_info.text())
            marker_items = [item for item in dialog.view.scene().items() if item.zValue() == 2]
            self.assertEqual(len(marker_items), 2)
            self.assertTrue(all((item.x(), item.y()) == (pixel[0] + .5, pixel[1] + .5) for item in marker_items))
            dialog.table.selectRow(0)
            self.wait(lambda: dialog.worker is None)
            self.assertNotIn('vertex_pixel', dialog.payload)
            self.assertTrue(dialog.vertex_info.isHidden())
            self.assertFalse(any(item.zValue() == 2 for item in dialog.view.scene().items()))

        with patch.object(ReconstructionReviewDialog, 'exec_', verify_dialog):
            page.measure_origin_button.click()
        self.assertIs(page.measurement, measurement)
        page.show_measurement(None)
        self.assertFalse(page.measure_origin_button.isEnabled())
        legacy = dict(report); legacy.pop('vertex_order')
        page.show_result(legacy, preview)
        page.show_measurement(measurement)
        self.assertFalse(page.measure_origin_button.isEnabled())

    def test_failed_read_retry_rechecks_original_hash_and_preserves_all_files(self):
        originals={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.fixture.manifest.parent.iterdir() if p.is_file()}
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame',side_effect=OSError('temporarily unavailable')):
            dialog=ReconstructionReviewDialog(self.report)
            self.wait(lambda:dialog.worker is None)
        try:
            self.assertIn('temporarily unavailable',dialog.status.text())
            self.assertTrue(dialog.reload_button.isEnabled())
            dialog.reload_button.click();self.wait(lambda:dialog.worker is None)
            self.assertTrue(dialog.payload['replay_matches'])
            self.assertEqual(dialog.payload['frame_id'],self.key)
            self.assertTrue(all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in originals.items()))
        finally:self.close(dialog)

    def test_filter_shrinking_table_still_reads_selected_rejected_frame(self):
        self.fixture.replace_image(1,np.full((64,90),17,dtype=np.uint8))
        report=self.fixture.reconstruct()
        dialog=ReconstructionReviewDialog(report)
        try:
            self.wait(lambda:dialog.worker is None)
            dialog.table.selectRow(1);self.wait(lambda:dialog.worker is None)
            dialog.filter.setCurrentIndex(1);self.wait(lambda:dialog.worker is None)
            self.assertEqual(dialog.table.rowCount(),1)
            self.assertEqual(dialog.selected_index(),1)
            self.assertEqual(dialog.payload['frame_id'],report['frames'][1]['frame_id'])
            self.assertTrue(dialog.payload['replay_matches'])
            self.assertEqual(dialog.payload['counts']['stripe_points'],0)
        finally:self.close(dialog)

    def test_cancel_waits_remains_responsive_and_discards_late_success(self):
        started,release=Event(),Event();payload=inspect_frame(self.report,self.key)
        def slow(*args,**kwargs):
            started.set();release.wait(5);return payload
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame',side_effect=slow):
            dialog=ReconstructionReviewDialog(self.report)
            try:
                self.wait(started.is_set);dialog.cancel_button.click()
                self.assertFalse(dialog.cancel_button.isEnabled());self.assertFalse(dialog.reload_button.isEnabled())
                self.assertIsNone(dialog.payload)
                ticks=[];QTimer.singleShot(0,lambda:ticks.append(1));self.wait(lambda:bool(ticks))
                release.set();self.wait(lambda:dialog.worker is None)
                self.assertIsNone(dialog.payload);self.assertTrue(dialog.reload_button.isEnabled())
                self.assertIn('读取已取消',dialog.status.text())
            finally:release.set();self.close(dialog)

    def test_new_selection_after_cancel_uses_latest_frame(self):
        started,release=Event(),Event();payload=inspect_frame(self.report,self.key)
        def slow(report,key,manifest,**kwargs):
            if key==self.key:started.set();release.wait(5);return payload
            return inspect_frame(report,key,manifest,**kwargs)
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame',side_effect=slow):
            dialog=ReconstructionReviewDialog(self.report)
            try:
                self.wait(started.is_set);dialog.cancel_button.click();dialog.table.selectRow(1)
                release.set();self.wait(lambda:dialog.worker is None and dialog.pending is None)
                self.assertEqual(dialog.payload['frame_id'],self.report['frames'][1]['frame_id'])
                self.assertNotIn('读取已取消',dialog.status.text())
            finally:release.set();self.close(dialog)

    def test_first_close_intent_waits_and_disables_navigation(self):
        started,release=Event(),Event();payload=inspect_frame(self.report,self.key)
        def slow(*args,**kwargs):started.set();release.wait(5);return payload
        with patch('scanner_app.reconstruction_review_dialog.inspect_frame',side_effect=slow):
            dialog=ReconstructionReviewDialog(self.report);dialog.show()
            try:
                self.wait(started.is_set);dialog.accept();dialog.reject()
                self.assertTrue(dialog.isVisible());self.assertEqual(dialog.pending_done,QDialog.Accepted)
                self.assertFalse(dialog.table.isEnabled());self.assertFalse(dialog.relocate.isEnabled())
                release.set();self.wait(lambda:dialog.worker is None)
                self.assertFalse(dialog.isVisible());self.assertEqual(dialog.result(),QDialog.Accepted)
                self.assertIsNone(dialog.payload)
            finally:release.set();self.close(dialog)

    def test_small_window_keeps_actions_and_scrolls_detailed_content(self):
        dialog=ReconstructionReviewDialog(self.report);dialog.resize(900,700);dialog.show()
        try:
            self.wait(lambda:dialog.worker is None);self.app.processEvents()
            dialog.summary.setText('详情较长的帧\n'*20);self.app.processEvents();self.app.processEvents()
            self.assertGreater(dialog.detail_scroll.verticalScrollBar().maximum(),0)
            for button in (dialog.reload_button,dialog.cancel_button,dialog.previous_button,dialog.next_button):
                self.assertTrue(dialog.rect().contains(button.mapTo(dialog,button.rect().bottomRight())))
            dialog.detail_scroll.ensureWidgetVisible(dialog.plot);self.app.processEvents()
            self.assertTrue(dialog.payload['replay_matches'])
        finally:self.close(dialog)
