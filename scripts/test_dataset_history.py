"""Recover dataset edits without deleting raw files or replaying acquisitions."""
from copy import deepcopy
from pathlib import Path
import time
import unittest

from PyQt5.QtCore import QItemSelectionModel, Qt, QPoint
from scanner_app.dataset_history import DatasetHistory
from scanner_app.work_document import load_document
import test_work_document as fixtures


def record(index, root='C:/dataset'):
    return dict(image_path=str(Path(root) / f'frame_{index:02d}.png'), image_sha256=f'{index:064x}',
                frame_id=f'frame_{index}', source='hardware', serial='CAM-A', width=640, height=480)


class HistoryTests(unittest.TestCase):
    def test_undo_redo_snapshots_are_immutable_and_new_edit_discards_redo(self):
        history = DatasetHistory()
        original = [record(1), record(2)]
        held = {original[1]['image_sha256']}
        history.record(original, held, original[:1], set(), 'remove')
        original[1]['serial'] = 'mutated outside'
        restored, holdout = history.restore(original[:1], set())
        self.assertEqual(restored[1]['serial'], 'CAM-A')
        self.assertEqual(holdout, held)
        removed, holdout = history.restore(restored, holdout, redo=True)
        self.assertEqual(len(removed), 1)
        restored, holdout = history.restore(removed, holdout)
        history.record(restored, holdout, restored, set(), 'roles')
        self.assertFalse(history.redo_label)
        self.assertEqual(history.undo_label, 'roles')

    def test_external_state_change_and_bounded_history_cannot_restore_unrelated_data(self):
        history = DatasetHistory(limit=2)
        records = []
        for index in range(1, 5):
            updated = records + [record(index)]
            history.record(records, set(), updated, set(), str(index)); records = updated
        self.assertEqual(len(history.entries), 2)
        with self.assertRaisesRegex(ValueError, '其他操作'):
            history.restore([record(99)], set())
        self.assertFalse(history.undo_label)
        tiny = DatasetHistory(max_bytes=1)
        self.assertFalse(tiny.record([], set(), records, set(), 'large'))
        self.assertFalse(tiny.undo_label)


class DatasetUIHistoryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.WorkDocumentTests(); self.fixture.setUpClass(); self.fixture.setUp()
        self.w = self.fixture.w; self.root = self.fixture.root
        self.records = [record(index, self.root) for index in range(1, 5)]
        for item in self.records: Path(item['image_path']).write_bytes(b'preserved raw image')
        self.w.change_dataset(self.records, set(), '导入图像')

    def tearDown(self):
        deadline = time.monotonic() + 5
        while self.w.session_catalog.worker is not None and time.monotonic() < deadline:
            self.fixture.app.processEvents(); time.sleep(.01)
        self.fixture.tearDown()

    def select(self, *rows):
        self.w.board_table.clearSelection()
        for row in rows:
            self.w.board_table.selectionModel().select(self.w.board_table.model().index(row, 0),
                QItemSelectionModel.Select | QItemSelectionModel.Rows)

    def test_filtering_deselects_hidden_rows_and_group_edit_preserves_visible_identity(self):
        self.select(0, 2)
        self.w.calibration_search.setText('frame_01')
        self.assertEqual(self.w.selected_calibration_hashes(), {self.records[0]['image_sha256']})
        self.w.holdout_button.click()
        self.assertEqual(self.w.calibration_holdout, {self.records[0]['image_sha256']})
        self.assertEqual(self.w.selected_calibration_hashes(), {self.records[0]['image_sha256']})
        self.w.calibration_role_filter.setCurrentIndex(1)
        self.assertEqual(self.w.selected_calibration_hashes(), set())
        self.assertFalse(self.w.remove_calibration_button.isEnabled())
        self.w.dataset_undo_button.click()
        self.assertEqual(self.w.calibration_holdout, set())
        self.assertFalse(self.w.board_table.isRowHidden(0))
        self.w.dataset_redo_button.click()
        self.assertEqual(self.w.calibration_holdout, {self.records[0]['image_sha256']})

    def test_remove_and_clear_are_reversible_and_never_touch_raw_files(self):
        before = {Path(item['image_path']): Path(item['image_path']).read_bytes() for item in self.records}
        self.select(1, 3); self.w.holdout_button.click()
        held = set(self.w.calibration_holdout)
        self.w.remove_calibration_button.click()
        self.assertEqual([item['frame_id'] for item in self.w.calibration_records], ['frame_1', 'frame_3'])
        self.w.dataset_undo_button.click()
        self.assertEqual(self.w.calibration_records, self.records)
        self.assertEqual(self.w.calibration_holdout, held)
        self.w.clear_calibration_button.click()
        self.assertEqual(self.w.calibration_records, [])
        self.w.dataset_undo_button.click()
        self.assertEqual(self.w.calibration_records, self.records)
        self.assertEqual(self.w.calibration_holdout, held)
        for path, data in before.items(): self.assertEqual(path.read_bytes(), data)

    def test_new_capture_is_a_separate_undo_step_and_no_recapture_on_redo(self):
        self.select(0); self.w.remove_calibration_button.click()
        fresh = record(5, self.root)
        fresh.update(session_frame_count=1, session_id='session', saved_utc='2026-11-13T06:00:00Z',
                     capture_intent={'add_to_calibration': True})
        self.w.on_saved(fresh)
        self.assertEqual(self.w.dataset_history.undo_label, '加入采集图')
        self.w.dataset_undo_button.click()
        self.assertEqual(len(self.w.calibration_records), 3)
        self.w.dataset_undo_button.click()
        self.assertEqual(self.w.calibration_records, self.records)
        for mock in self.fixture.mocks[:4]: mock.reset_mock()
        self.w.dataset_redo_button.click(); self.w.dataset_redo_button.click()
        self.assertEqual(self.w.calibration_records[-1], fresh)
        for mock in self.fixture.mocks[:4]: mock.assert_not_called()

    def test_save_recovery_keep_groups_but_new_work_clears_history_and_filters(self):
        self.select(1); self.w.holdout_button.click()
        self.w.calibration_search.setText('frame_02')
        path = self.root / 'work.luma.json'
        self.assertTrue(self.w.work_document.save_to(path))
        restored = load_document(path)
        self.assertEqual(set(restored['intrinsics']['holdout_hashes']), self.w.calibration_holdout)
        self.w.work_document.apply(restored)
        self.assertFalse(self.w.dataset_undo_button.isEnabled())
        self.assertEqual(self.w.calibration_search.text(), '')
        self.assertEqual(self.w.calibration_records, self.records)
        self.assertEqual(self.w.calibration_holdout, {self.records[1]['image_sha256']})
        self.w.analysis = object(); self.w.refresh_calibration_actions()
        old = deepcopy(self.w.calibration_records)
        self.w.clear_calibration(); self.w.undo_dataset()
        self.assertEqual(self.w.calibration_records, old)
        self.w.analysis = None

    def test_compact_wrapped_card_keeps_table_and_controls_separate(self):
        self.w.show(); self.w.switch_page(1)
        for width, height in ((1560, 980), (1100, 760), (1560, 980)):
            self.w.resize(width, height)
            for _ in range(4): self.fixture.app.processEvents()
            card = self.w.board_table.parentWidget()
            table_bottom = self.w.board_table.mapTo(card, QPoint(0, self.w.board_table.height())).y()
            buttons_top = self.w.holdout_button.mapTo(card, QPoint(0, 0)).y()
            self.assertGreaterEqual(buttons_top, table_bottom)
            self.assertGreaterEqual(card.height(), card.box.totalHeightForWidth(card.width()))


if __name__ == '__main__': unittest.main()
