"""Offline tests for appending a committed camera frame to a capture session."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scanner_app.core import SessionStore


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = SessionStore(self.temp.name)
        self.gray = np.arange(16, dtype=np.uint8).reshape(4, 4)
        self.first = self.store.save(self.gray, {"source": "hardware"}, {})
        self.directory = self.store.directory
        self.manifest = self.directory / "manifest.jsonl"
        self.original_index = self.manifest.read_bytes()
        self.original_files = set((self.directory / "raw").iterdir())

    def inject_partial_write(self, filename):
        write_synced = self.store._write_synced

        def partial(stream, contents):
            if Path(stream.name).match(filename):
                stream.write(contents[:15])
                raise OSError("injected partial write")
            write_synced(stream, contents)

        return patch.object(self.store, "_write_synced", side_effect=partial)

    def test_success_has_matching_sidecar_index_and_portable_path(self):
        records, interrupted = self.store.records(self.directory)
        self.assertFalse(interrupted)
        self.assertEqual(records, [self.first])
        path = Path(self.first["image_path"])
        self.assertEqual(path, self.directory / self.first["image_relative_path"])
        self.assertEqual(self.first["image_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(json.loads(path.with_suffix(".json").read_bytes()), records[0])
        moved = self.directory.with_name("moved")
        self.directory.rename(moved)
        moved_records, _ = self.store.records(moved)
        self.assertEqual(Path(moved_records[0]["image_path"]), moved / self.first["image_relative_path"])
        self.assertEqual(moved_records[0]["frame_id"], self.first["frame_id"])

    def test_invalid_roi_or_unserializable_metadata_never_creates_frame_files(self):
        with self.assertRaisesRegex(ValueError, "ROI"):
            self.store.save(self.gray, {"source": "hardware"}, {}, (3, 3, 2, 2))
        with self.assertRaises(TypeError):
            self.store.save(self.gray, {"source": "hardware", "bad_value": object()}, {})
        self.assertEqual(set((self.directory / "raw").iterdir()), self.original_files)
        self.assertEqual(self.manifest.read_bytes(), self.original_index)

    def test_partial_sidecar_write_removes_only_this_attempts_files(self):
        with self.inject_partial_write("*.json"):
            with self.assertRaisesRegex(OSError, "injected partial write"):
                self.store.save(self.gray, {"source": "hardware"}, {})
        self.assertEqual(set((self.directory / "raw").iterdir()), self.original_files)
        self.assertEqual(self.manifest.read_bytes(), self.original_index)
        self.assertEqual(self.store.count, 1)

    def test_partial_index_append_restores_existing_tail_and_allows_retry(self):
        with self.inject_partial_write("manifest.jsonl"):
            with self.assertRaisesRegex(OSError, "injected partial write"):
                self.store.save(self.gray, {"source": "hardware"}, {})
        self.assertEqual(self.manifest.read_bytes(), self.original_index)
        self.assertEqual(set((self.directory / "raw").iterdir()), self.original_files)
        second = self.store.save(self.gray, {"source": "hardware"}, {})
        self.assertEqual(self.store.records(self.directory), ([self.first, second], False))
        self.assertEqual(self.store.count, 2)

    def test_unknown_tail_is_preserved_with_uncommitted_raw_for_inspection(self):
        write_synced = self.store._write_synced

        def add_foreign_tail(stream, contents):
            if Path(stream.name).name == "manifest.jsonl":
                stream.write(b"foreign data")
                raise OSError("concurrent write")
            write_synced(stream, contents)

        with patch.object(self.store, "_write_synced", side_effect=add_foreign_tail):
            with self.assertRaisesRegex(SessionStore.UnverifiedIndexWrite, "已保留"):
                self.store.save(self.gray, {"source": "hardware"}, {})
        self.assertEqual(self.manifest.read_bytes(), self.original_index + b"foreign data")
        self.assertEqual(len(set((self.directory / "raw").iterdir()) - self.original_files), 2)
        self.assertEqual(self.store.records(self.directory), ([self.first], True))
        self.assertEqual(self.store.count, 1)

    def test_interrupted_tail_is_reported_without_altering_existing_captures(self):
        with self.manifest.open("ab") as stream:
            stream.write(b'{"frame_id":"uncommitted')
        snapshot = self.manifest.read_bytes()
        self.assertEqual(self.store.records(self.directory), ([self.first], True))
        summary, = self.store.sessions()
        self.assertEqual(summary["frames"], 1)
        self.assertTrue(summary["manifest_interrupted"])
        with self.assertRaisesRegex(RuntimeError, "新建会话"):
            self.store.save(self.gray, {"source": "hardware"}, {})
        self.assertEqual(self.manifest.read_bytes(), snapshot)
        self.assertEqual(set((self.directory / "raw").iterdir()), self.original_files)

    def test_malformed_complete_row_is_reported_instead_of_silently_dropped(self):
        with self.manifest.open("ab") as stream:
            stream.write(b"invalid\n")
        with self.assertRaisesRegex(ValueError, "第 2 行无效"):
            self.store.records(self.directory)

    def test_failed_new_session_retains_previous_active_session(self):
        with self.inject_partial_write("session.json"):
            with self.assertRaisesRegex(OSError, "injected partial write"):
                self.store.new("demo")
        self.assertEqual(self.store.directory, self.directory)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [self.directory])
        self.assertEqual(self.manifest.read_bytes(), self.original_index)


if __name__ == "__main__":
    unittest.main()
