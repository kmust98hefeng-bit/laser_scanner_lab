"""Offline reconstruction regressions using independently projected Mono8 fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

import cv2
import numpy as np

from scanner_app.core import SessionStore
from scanner_app.reconstruction import extract_stripe, intersect_camera_rays, run_reconstruction


SIZE = [90, 64]
MATRIX = np.array([[180., 0., 44.5], [0., 188., 31.5], [0., 0., 1.]])
DISTORTION = np.array([.075, -.016, .002, -.003, .004])


def projected_stripe(phase):
    """Render a bent, disconnected stripe from points on the known z=210 mm plane."""
    width, height = SIZE
    rows = np.r_[8:23, 35:53]
    x = 9.4 + 4.8 * np.sin((rows + phase) / 12)
    y = (rows - MATRIX[1, 2]) * 210 / MATRIX[1, 1]
    for _ in range(8):
        points = np.column_stack((x, y, np.full(len(rows), 210.)))
        pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, DISTORTION)[0].reshape(-1, 2)
        y += (rows - pixels[:, 1]) * 210 / MATRIX[1, 1]
    np.testing.assert_allclose(pixels[:, 1], rows, atol=1e-9)
    gray = np.full((height, width), 17, dtype=np.uint8)
    stripe = 17 + 168 * np.exp(-0.5 * ((np.arange(width) - pixels[:, :1]) / 0.83) ** 2)
    gray[rows] = np.rint(stripe).astype(np.uint8)
    return gray, points


class ReconstructionTests(unittest.TestCase):
    def test_cancellation_discards_pending_output_and_allows_retry(self):
        from scanner_app.task_control import TaskCancelled
        self.geometry.write_text(json.dumps(self.parameters), encoding='utf-8')
        original = self.manifest.read_bytes()
        for phase in ('提取条纹并重建', '写入点云', '保存结果'):
            cancel = Event()
            def progress(done, total, message):
                if message == phase:
                    cancel.set()
            with self.subTest(phase=phase), self.assertRaises(TaskCancelled):
                run_reconstruction(self.manifest, self.intrinsics, self.geometry, self.output,
                                   cancel_event=cancel, on_progress=progress)
            self.assertEqual(list(self.output.iterdir()) if self.output.exists() else [], [])
            self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(self.reconstruct()['status'], 'completed')

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.output = root / "results"
        self.geometry = root / "geometry.json"
        self.intrinsics = root / "intrinsics.json"
        serial = "DEMO-MONO-001"
        self.intrinsics.write_text(json.dumps({"source": "demo", "serial": serial,
                                               "model": "OpenCV pinhole + Brown distortion", "image_size": SIZE,
                                               "camera_matrix": MATRIX.tolist(), "distortion": DISTORTION.tolist()}),
                                   encoding="utf-8")
        store = SessionStore(root / "captures")
        self.records, self.expected = [], []
        self.parameters = {"schema_version": 1,
                           "laser_plane": {"laser_id": "line_1", "coefficients": [0, 0, 2, -420]},
                           "stripe": {"scan_axis": "rows", "roi": [18, 4, 58, 54], "min_contrast": 25},
                           "poses": []}
        for phase, angle in [(0, .29), (19, -.47)]:
            gray, points = projected_stripe(phase)
            record = store.save(gray, {"source": "demo", "serial": serial, "pixel_format": "Mono8",
                                       "width": SIZE[0], "height": SIZE[1]}, {"stage_reported_coordinate": 99999})
            self.records.append(record)
            transform = np.eye(4)
            transform[:3, :3] = cv2.Rodrigues(np.array([.04, -.08, angle]))[0]
            transform[:3, 3] = [phase, -3, 12]
            self.parameters["poses"].append({"frame_id": record["frame_id"], "image_sha256": record["image_sha256"],
                                             "source": "synthetic", "reference_from_camera": transform.tolist()})
            self.expected.append(np.array([(transform @ np.r_[p, 1.])[:3] for p in points]))
        self.manifest = store.directory / "manifest.jsonl"

    def reconstruct(self, **options):
        self.geometry.write_text(json.dumps(self.parameters), encoding="utf-8")
        return run_reconstruction(self.manifest, self.intrinsics, self.geometry, self.output, **options)

    def write_manifest(self):
        self.manifest.write_text("".join(json.dumps(record) + "\n" for record in self.records), encoding="utf-8")

    def test_only_matching_explicit_laser_annotations_are_accepted(self):
        from scanner_app.laser_capture import declared_laser
        self.records[0]['laser_capture'] = declared_laser('on', 'line_2')
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'line_2.*line_1'):
            self.reconstruct()
        self.assertFalse(self.output.exists())
        self.records[0]['laser_capture'] = declared_laser('off')
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, '关光.*line_1'):
            self.reconstruct()
        self.records[0]['laser_capture'] = declared_laser('on', 'line_1')
        self.write_manifest()
        self.assertEqual(self.reconstruct()['status'], 'completed')

    def replace_image(self, index, image):
        record = self.records[index]
        path = Path(record["image_path"])
        self.assertTrue(cv2.imwrite(str(path), image))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record["image_sha256"] = digest
        self.parameters["poses"][index]["image_sha256"] = digest
        self.write_manifest()

    def test_projected_stripes_transform_to_known_cloud_and_commit_artifacts(self):
        manifest_bytes = self.manifest.read_bytes()
        result = self.reconstruct()
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["accepted_frames"], result["rejected_frames"]), (2, 0))
        self.assertEqual(result["laser_plane_camera"], [0., 0., 1., -210.])
        self.assertEqual(result["units"], "mm")
        expected = np.concatenate(self.expected)
        self.assertEqual(result["vertex_count"], len(expected))
        for frame in result["frames"]:
            self.assertEqual(frame["stripe_points"], 33)
            self.assertEqual(frame["invalid_intersections"], 0)
            self.assertEqual(frame["low_contrast"], 21)
        with Path(result["ply_path"]).open(encoding="ascii") as stream:
            header = [stream.readline().strip() for _ in range(8)]
            self.assertEqual(header[:2], ["ply", "format ascii 1.0"])
            self.assertIn(f"element vertex {len(expected)}", header)
            self.assertEqual(header[-1], "end_header")
            np.testing.assert_allclose(np.loadtxt(stream), expected, atol=.07)
        self.assertEqual(json.loads(Path(result["result_path"]).read_text(encoding="utf-8")), result)
        self.assertEqual(result["inputs"]["manifest"]["sha256"], hashlib.sha256(manifest_bytes).hexdigest())
        repeat = self.reconstruct()
        self.assertNotEqual(result["result_path"], repeat["result_path"])
        self.assertEqual(self.manifest.read_bytes(), manifest_bytes)

    def test_multi_laser_bundle_button_reconstructs_and_replays_each_plane(self):
        import os
        import time
        from copy import deepcopy
        from unittest.mock import patch
        import test_scanner_laser_calibration as fixture
        from scanner_app.laser_capture import declared_laser
        from scanner_app.cloud_io import load_result
        from scanner_app.reconstruction_review import inspect_frame

        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from scanner_app.reconstruction_page import ReconstructionPage

        source = fixture.LaserCalibrationTests()
        source.setUp()
        self.addCleanup(source.doCleanups)
        calibration = source.calibrate()
        serial = self.records[0]['serial']
        paths = []
        for index, depth in enumerate((210, 315), 1):
            report = deepcopy(calibration)
            report.update(camera_serial=serial, image_size=SIZE,
                          laser_plane=dict(laser_id=f'line_{index}', coefficients=[0, 0, 1, -depth]),
                          stripe=dict(scan_axis='rows', min_contrast=25, roi=[18, 4, 58, 54 if index == 1 else 51]))
            report['inputs']['intrinsics']['sha256'] = hashlib.sha256(self.intrinsics.read_bytes()).hexdigest()
            path = self.intrinsics.with_name(f'line_{index}.json')
            path.write_text(json.dumps(report), encoding='utf-8')
            paths.append(str(path))
        for index, record in enumerate(self.records, 1):
            record['laser_capture'] = declared_laser('on', f'line_{index}')
        self.write_manifest()
        del self.parameters['stripe'], self.parameters['laser_plane']
        self.geometry.write_text(json.dumps(self.parameters), encoding='utf-8')
        app = QApplication.instance() or QApplication([])
        page = ReconstructionPage()

        def wait():
            deadline = time.monotonic() + 5
            while page.worker is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertIsNone(page.worker)

        try:
            page.set_manifest(self.manifest)
            page.set_path(page.intrinsics_path, self.intrinsics)
            page.set_path(page.geometry_path, self.geometry)
            with patch('scanner_app.reconstruction_page.ROOT', self.output.parent), patch(
                'scanner_app.reconstruction_page.QFileDialog.getOpenFileNames', return_value=(paths, 'JSON')):
                page.laser_bundle_button.click()
            bundle = Path(page.laser_calibration_path.text())
            self.assertTrue(bundle.is_file())
            with patch('scanner_app.reconstruction_check.ROOT', self.output.parent):
                page.check_button.click(); wait()
            self.assertEqual(page.input_check['laser_frame_counts'], {'line_1': 1, 'line_2': 1})
            with patch('scanner_app.reconstruction.ROOT', self.output.parent):
                page.run_button.click(); wait()
            self.assertIn('line_1 1 · line_2 1', page.output_summary.text())
            report, cloud = load_result(page.result['result_path'])
            self.assertEqual([frame['laser_id'] for frame in report['frames']], ['line_1', 'line_2'])
            self.assertEqual([frame['profiles'] for frame in report['frames']], [54, 51])
            second = np.asarray(self.parameters['poses'][1]['reference_from_camera'])
            camera = (self.expected[1] - second[:3, 3]) @ second[:3, :3]
            expected = np.concatenate([self.expected[0], camera * 1.5 @ second[:3, :3].T + second[:3, 3]])
            np.testing.assert_allclose(cloud['points'], expected, atol=.11)
            replay = inspect_frame(report, self.records[1]['frame_id'], vertex=report['frames'][0]['vertex_count'])
            self.assertTrue(replay['replay_matches'])
            self.assertEqual(replay['profile']['roi'][-1], 51)
            self.assertEqual(replay['vertex_pixel'], tuple(replay['pixels'][0]))
            from scanner_app.stripe_setup import preview_stripe, save_stripe_revision
            preview = preview_stripe(dict(manifest_path=self.manifest, intrinsics_path=self.intrinsics,
                geometry_path=self.geometry, laser_calibration_path=bundle), 1,
                dict(scan_axis='rows', min_contrast=250, roi=[18, 4, 58, 51]))
            revision = save_stripe_revision(preview, self.output.parent / 'revisions')
            revised = run_reconstruction(self.manifest, self.intrinsics, revision, self.output,
                                         laser_calibration_path=bundle)
            self.assertEqual(revised['laser_channels']['line_1']['stripe']['min_contrast'], 25)
            self.assertGreater(revised['frames'][0]['vertex_count'], 0)
            self.assertEqual(revised['frames'][1]['vertex_count'], 0)
            page.set_path(page.geometry_path, revision)
            with patch('scanner_app.reconstruction_check.ROOT', self.output.parent):
                page.check_stripes_button.click(); wait()
            self.assertEqual(page.input_check['stripe_summary'], dict(checked_frames=2, zero_stripe_frames=1))
            stripe_rows = [r for r in page.input_check['checks'] if r['category'] == '条纹']
            self.assertEqual([r['laser_id'] for r in stripe_rows], ['line_1', 'line_2'])
            for row, frame in zip(stripe_rows, revised['frames']):
                self.assertEqual(row['stripe_counts'], {key: frame[key] for key in row['stripe_counts']})
            self.records[1].pop('laser_capture')
            self.write_manifest()
            with self.assertRaisesRegex(ValueError, '缺少单路开光标注'):
                self.reconstruct(laser_calibration_path=bundle)
        finally:
            page.close()
            app.processEvents()

    def test_stripe_dialog_saves_reviewed_parameters_as_new_geometry(self):
        import os
        import time
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from scanner_app.stripe_setup import StripeSetupDialog

        self.geometry.write_text(json.dumps(self.parameters), encoding='utf-8')
        before = self.geometry.read_bytes()
        app = QApplication.instance() or QApplication([])
        dialog = StripeSetupDialog(dict(manifest_path=self.manifest, intrinsics_path=self.intrinsics,
            geometry_path=self.geometry), self.output.parent / 'revisions')

        def wait():
            deadline = time.monotonic() + 5
            while dialog.worker is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertIsNone(dialog.worker)

        try:
            wait()
            self.assertEqual(dialog.preview['counts']['stripe_points'], 33)
            dialog.contrast.setValue(250)
            self.assertFalse(dialog.save_button.isEnabled())
            dialog.refresh_button.click(); wait()
            self.assertEqual(dialog.preview['counts']['stripe_points'], 0)
            dialog.save_button.click(); wait()
            self.assertEqual(dialog.result(), dialog.Accepted)
            self.assertEqual(self.geometry.read_bytes(), before)
            result = run_reconstruction(self.manifest, self.intrinsics, dialog.result_path, self.output)
            self.assertEqual(result['status'], 'no_valid_points')
        finally:
            dialog.close()
            wait()

    def test_pose_must_match_each_frame_with_rigid_independent_provenance(self):
        first, second = self.parameters["poses"]
        reflected = np.eye(4)
        reflected[0, 0] = -1
        cases = [
            ([first], "Missing independent pose"),
            ([first, first, second], "Duplicate pose"),
            ([first, {**second, "frame_id": "unmatched"}], "unknown frame"),
            ([first, {**second, "image_sha256": "0" * 64}], "Pose image SHA-256"),
            ([first, {**second, "source": "latest_unsynchronized_stage_state"}], "requires source 'synthetic'"),
            ([first, {**second, "reference_from_camera": reflected.tolist()}], "proper rigid transform"),
        ]
        for poses, message in cases:
            with self.subTest(message=message):
                self.parameters["poses"] = poses
                with self.assertRaisesRegex(ValueError, message):
                    self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_hardware_source_refuses_synthetic_poses(self):
        intrinsics = json.loads(self.intrinsics.read_text(encoding="utf-8"))
        self.intrinsics.write_text(json.dumps({**intrinsics, "source": "hardware"}), encoding="utf-8")
        for record in self.records:
            record["source"] = "hardware"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "requires source 'independent_measurement'"):
            self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_changed_capture_bytes_are_refused_before_output(self):
        path = Path(self.records[-1]["image_path"])
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "image SHA-256 does not match"):
            self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_copied_session_missing_raw_does_not_use_original(self):
        import shutil
        copied = self.manifest.parent.with_name('copied')
        shutil.copytree(self.manifest.parent, copied)
        self.manifest = copied / self.manifest.name
        (copied / self.records[0]['image_relative_path']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.reconstruct()
        self.assertTrue(Path(self.records[0]['image_path']).exists())

    def test_relocated_session_fallback_is_contained_and_still_checks_sha256(self):
        original = self.manifest.read_bytes()
        moved = self.manifest.parent.rename(self.manifest.parent.with_name("relocated"))
        self.manifest = moved / self.manifest.name
        self.assertEqual(self.reconstruct()["status"], "completed")
        self.assertEqual(self.manifest.read_bytes(), original)
        record = self.records[0]
        raw = moved / record["image_relative_path"]
        with raw.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "image SHA-256 does not match"):
            self.reconstruct()
        record["image_relative_path"] = "../outside.png"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "fallback escapes its session"):
            self.reconstruct()

    def test_laser_calibration_artifact_supplies_plane_and_default_stripe(self):
        artifact = self.geometry.with_name("laser_plane.json")
        plane = self.parameters.pop("laser_plane")
        stripe = self.parameters.pop("stripe")
        calibration = {"schema_version": 1, "status": "completed", "units": "mm",
                       "coordinate_frame": "OpenCV camera frame", "source": "demo",
                       "camera_serial": "DEMO-MONO-001", "image_size": SIZE,
                       "laser_plane": plane, "stripe": stripe,
                       "inputs": {"intrinsics": {"sha256": hashlib.sha256(self.intrinsics.read_bytes()).hexdigest()}}}
        artifact.write_text(json.dumps(calibration), encoding="utf-8")
        result = self.reconstruct(laser_calibration_path=artifact)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["laser_plane_camera"], [0., 0., 1., -210.])
        self.assertEqual(result["stripe"], stripe)
        self.assertEqual(result["inputs"]["laser_calibration"]["sha256"],
                         hashlib.sha256(artifact.read_bytes()).hexdigest())
        self.parameters["stripe"] = {**stripe, "min_contrast": 35}
        self.assertEqual(self.reconstruct(laser_calibration_path=artifact)["stripe"]["min_contrast"], 35)
        self.parameters["laser_plane"] = plane
        with self.assertRaisesRegex(ValueError, "Select a laser calibration report or supply laser_plane"):
            self.reconstruct(laser_calibration_path=artifact)
        self.parameters.pop("laser_plane")
        with self.intrinsics.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "different camera intrinsics"):
            self.reconstruct(laser_calibration_path=artifact)

    def test_decoded_image_must_be_raw_mono8_at_the_calibrated_dimensions(self):
        width, height = SIZE
        cases = [
            (np.zeros((height, width, 3), np.uint8), "one uint8 Mono8 channel"),
            (np.zeros((height, width), np.uint16), "one uint8 Mono8 channel"),
            (np.zeros((height, width - 1), np.uint8), "decoded dimensions"),
        ]
        for image, message in cases:
            with self.subTest(message=message, shape=image.shape, dtype=image.dtype):
                self.replace_image(0, image)
                with self.assertRaisesRegex(ValueError, message):
                    self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_out_of_bounds_stripe_roi_is_rejected(self):
        self.parameters["stripe"]["roi"] = [18, 4, SIZE[0], 54]
        with self.assertRaisesRegex(ValueError, "roi exceeds the raw image"):
            self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_capture_calibration_source_serial_and_window_must_agree(self):
        self.records[0]["settings_readback"] = {"capture_window": [3, 0, *SIZE]}
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "acquisition window"):
            self.reconstruct()
        self.records[0].pop("settings_readback")
        self.records[0]["acquisition_window"] = dict(offset_px=[3, 0], size_px=SIZE)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "acquisition window"):
            self.reconstruct()
        self.records[0].pop("acquisition_window")
        self.records[0]["serial"] = "another-camera"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "camera serial differs"):
            self.reconstruct()
        intrinsics = json.loads(self.intrinsics.read_text(encoding="utf-8"))
        self.intrinsics.write_text(json.dumps({**intrinsics, "source": "hardware"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "have different sources"):
            self.reconstruct()
        self.assertFalse(self.output.exists())

    def test_partial_and_empty_clouds_report_unusable_frames(self):
        blank = np.full((SIZE[1], SIZE[0]), 17, dtype=np.uint8)
        self.replace_image(1, blank)
        result = self.reconstruct()
        self.assertEqual(result["status"], "partial")
        self.assertEqual((result["accepted_frames"], result["rejected_frames"]), (1, 1))
        self.assertEqual(result["vertex_count"], len(self.expected[0]))
        self.assertEqual(result["frames"][1]["status"], "no_valid_points")
        self.replace_image(0, blank)
        result = self.reconstruct()
        self.assertEqual(result["status"], "no_valid_points")
        self.assertEqual(result["vertex_count"], 0)
        self.assertIsNone(result["ply_path"])
        self.assertEqual(list(Path(result["result_path"]).parent.glob("*.ply")), [])

    def test_stripe_filters_flat_saturated_edge_and_ambiguous_profiles(self):
        image = np.full((7, 20), 20, np.uint8)
        image[2, 7] = 255
        image[3, 2] = 160
        image[4, [7, 13]] = [160, 149]
        image[5, 8:11] = [61, 150, 94]
        profile = {"roi": [2, 1, 16, 5], "scan_axis": "rows", "min_contrast": 25}
        points, counts = extract_stripe(image, profile)
        self.assertEqual(counts, {"profiles": 5, "low_contrast": 1, "saturated": 1, "at_roi_edge": 1,
                                  "ambiguous": 1, "stripe_points": 1})
        np.testing.assert_allclose(points, [[9 + (74 - 41) / 245, 5]])
        column_profile = {**profile, "roi": [1, 2, 5, 16], "scan_axis": "columns"}
        column_points, column_counts = extract_stripe(image.T, column_profile)
        self.assertEqual(column_counts, counts)
        np.testing.assert_allclose(column_points, points[:, ::-1])

    def test_parallel_and_behind_camera_rays_are_discarded(self):
        pixels = np.array([[0., 0.], [-1., 0.], [1., 0.]])
        points = intersect_camera_rays(pixels, np.eye(3), np.zeros(5), np.array([1., 0., 0., -10.]))
        np.testing.assert_allclose(points, [[10., 0., 10.]])


if __name__ == "__main__":
    unittest.main()
