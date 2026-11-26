"""Large point batches remain incremental; no partial result is published."""
from contextlib import ExitStack
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from scanner_app.cloud_io import read_cloud
from scanner_app.cloud_writer import StreamingCloud
from scanner_app import reconstruction
import test_scanner_reconstruction as fixtures


def synthetic_pipeline(root, frame_count=64, points_per_frame=4096):
    """Synthetic geometry stream for storage/memory tests, not camera validation."""
    keys = [f'frame_{index}' for index in range(frame_count)]
    transforms = {}
    for index, key in enumerate(keys):
        matrix = np.eye(4); matrix[0, 3] = index
        transforms[key] = matrix
    points = np.column_stack((np.arange(points_per_frame), -np.arange(points_per_frame), np.ones(points_per_frame)))
    prepared = dict(manifest_path=root / 'synthetic_manifest.jsonl',
        records={key: {'image_sha256': 'a' * 64} for key in keys}, source='demo', serial='SYNTHETIC', size=[1, 1],
        matrix=np.eye(3), distortion=np.zeros(5), inputs={}, laser_id='synthetic', plane=np.array([0., 0, 1, -1]),
        profile={}, transforms=transforms, pose_source='synthetic', scan_coverage=None)
    return prepared, points


def mocked_pipeline(module, prepared, points):
    stack = ExitStack()
    stack.enter_context(patch.object(module, 'prepare_reconstruction', new=lambda *_, **kwargs: prepared))
    stack.enter_context(patch.object(module, '_read_frame', new=lambda *_: np.zeros((1, 1), np.uint8)))
    stack.enter_context(patch.object(module, 'extract_stripe', new=lambda *_: (np.zeros((len(points), 2)), {})))
    stack.enter_context(patch.object(module, '_indexed_ray_intersections',
                                     new=lambda *_: (points.copy(), np.arange(len(points)))))
    return stack


class StreamingReconstructionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_batches_preserve_order_count_precision_and_reader_compatibility(self):
        path = self.root / 'cloud.ply'
        batches = [np.array([[1.25, -2.5, 3.75], [4., 5., 6.]]), np.empty((0, 3)), np.array([[7., 8., 9.]])]
        with StreamingCloud(path) as writer:
            for batch in batches: writer.append(batch)
            writer.finalize()
            with self.assertRaises(ValueError): writer.append(batches[0])
        loaded = read_cloud(path, 3)
        np.testing.assert_array_equal(loaded['points'], np.vstack(batches))
        self.assertEqual(loaded['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        previous = path.read_bytes()
        with self.assertRaises(FileExistsError):
            with StreamingCloud(path): pass
        self.assertEqual(path.read_bytes(), previous)

    def test_writer_rejects_nonfinite_shape_range_and_capacity(self):
        batches = (np.array([[np.nan, 0, 0]]), np.array([[1, 2]]), np.array([[1e151, 0, 0]]))
        for index, batch in enumerate(batches):
            with StreamingCloud(self.root / f'bad_{index}.ply') as writer:
                with self.assertRaises(ValueError): writer.append(batch)
        with StreamingCloud(self.root / 'limit.ply') as writer, patch.object(writer, 'MAX_VERTICES', 3):
            writer.append(np.zeros((2, 3)))
            with self.assertRaisesRegex(ValueError, '分段重建'): writer.append(np.zeros((2, 3)))

    def test_long_stream_releases_previous_point_batches_and_writes_correct_geometry(self):
        prepared, points = synthetic_pipeline(self.root, frame_count=96, points_per_frame=2048)
        references, live = [], []
        original = StreamingCloud.append
        def append(writer, batch, **kwargs):
            references.append(weakref.ref(batch)); live.append(sum(ref() is not None for ref in references))
            return original(writer, batch, **kwargs)
        with mocked_pipeline(reconstruction, prepared, points), patch.object(StreamingCloud, 'append', append):
            result = reconstruction.run_reconstruction('unused', 'unused', 'unused', self.root / 'results')
        self.assertEqual(len(references), 96); self.assertEqual(max(live), 1)
        self.assertFalse(any(ref() is not None for ref in references))
        self.assertEqual(result['vertex_count'], 96 * 2048)
        loaded = read_cloud(result['ply_path'], result['vertex_count'], limit=300, expected_sha256=result['ply_sha256'])
        np.testing.assert_array_equal(loaded['bounds_mm'], [[0, -2047, 1], [2047 + 95, 0, 1]])
        self.assertLessEqual(len(loaded['points']), 300)
        self.assertEqual(sorted(path.name for path in Path(result['result_path']).parent.iterdir()), ['cloud.ply', 'report.json'])

    def test_late_write_and_finalize_failures_preserve_existing_results_and_raw_inputs(self):
        fx = fixtures.ReconstructionTests(); fx.setUp(); self.addCleanup(fx.doCleanups)
        sentinel = fx.output / 'previous_result'; sentinel.mkdir(parents=True)
        previous = sentinel / 'cloud.ply'; previous.write_bytes(b'previous result untouched')
        originals = {Path(row['image_path']): Path(row['image_path']).read_bytes() for row in fx.records}
        original_append = StreamingCloud.append
        calls = []
        def failing_append(writer, points, **kwargs):
            original_append(writer, points, **kwargs); calls.append(len(points))
            if len(calls) == 2: raise OSError('simulated disk full')
        with patch.object(StreamingCloud, 'append', failing_append), self.assertRaisesRegex(OSError, 'disk full'):
            fx.reconstruct()
        self.assertEqual(len(calls), 2)
        with patch('scanner_app.cloud_writer.os.fsync', side_effect=OSError('flush failed')), self.assertRaisesRegex(OSError, 'flush failed'):
            fx.reconstruct()
        self.assertEqual(list(fx.output.iterdir()), [sentinel])
        self.assertEqual(previous.read_bytes(), b'previous result untouched')
        self.assertTrue(all(path.read_bytes() == data for path, data in originals.items()))

    def test_cancel_after_a_written_frame_removes_private_cloud_and_retry_succeeds(self):
        from threading import Event
        from scanner_app.task_control import TaskCancelled
        fx = fixtures.ReconstructionTests(); fx.setUp(); self.addCleanup(fx.doCleanups)
        event = Event()
        def progress(done, total, message):
            if message == '提取条纹并重建' and done == 1: event.set()
        with self.assertRaises(TaskCancelled): fx.reconstruct(cancel_event=event, on_progress=progress)
        self.assertFalse(fx.output.exists())
        result = fx.reconstruct()
        self.assertEqual(result['accepted_frames'], 2)
        self.assertEqual(len(list(fx.output.iterdir())), 1)


if __name__ == '__main__':
    unittest.main()
