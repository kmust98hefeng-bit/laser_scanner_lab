"""Portable result round trips and transactional failure preservation."""
import hashlib
import json
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.cloud_io import load_result
from scanner_app.result_export import export_result, encode
from scanner_app.result_import import import_result, LIMITS
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled
import test_scanner_reconstruction as fixtures


class ResultImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = fixtures.ReconstructionTests(); self.fx.setUp(); self.addCleanup(self.fx.doCleanups)
        self.report, self.preview = load_result(self.fx.reconstruct()['result_path'])
        self.package = self.fx.output / 'delivery.zip'
        self.output = self.fx.output / 'imports'
        self.measurement = dict(indices=self.preview['indices'][:2].tolist(), points_mm=self.preview['points'][:2].tolist())
        self.export(self.report, self.package, self.measurement)
        with zipfile.ZipFile(self.package) as archive:
            self.members = {name: archive.read(name) for name in archive.namelist()}
        self.originals = {p:p.read_bytes() for p in Path(self.report['result_path']).parent.iterdir() if p.is_file()}

    def export(self, report, destination, measurement=None):
        return export_result(report['result_path'], destination, expected_report_sha256=report['viewer_report_sha256'],
            expected_ply_sha256=report['viewer_ply_sha256'], measurement=measurement)

    def rewrite(self, edits, *, rehash=True):
        values = dict(self.members); values.update(edits)
        if rehash:
            manifest = json.loads(values['manifest.json'])
            for name in set(edits) & set(manifest['files']):
                manifest['files'][name] = dict(bytes=len(values[name]), sha256=hashlib.sha256(values[name]).hexdigest())
            values['manifest.json'] = encode(manifest)
        with zipfile.ZipFile(self.package, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, raw in values.items(): archive.writestr(name, raw)

    def clean_output(self):
        self.assertEqual(list(self.output.iterdir()) if self.output.exists() else [], [])
        for path, data in self.originals.items(): self.assertEqual(path.read_bytes(), data)

    def wait(self, page):
        deadline = time.monotonic()+5
        while page.worker is not None and time.monotonic()<deadline: self.app.processEvents(); time.sleep(.005)
        self.assertIsNone(page.worker)

    def test_real_export_import_reexport_restores_cloud_measurement_and_source_hashes(self):
        raw = self.package.read_bytes()
        report, preview, measurement = import_result(self.package, self.output)
        directory = Path(report['result_path']).parent
        self.assertEqual(directory.parent, self.output)
        np.testing.assert_array_equal(preview['points'], self.preview['points'])
        self.assertEqual(measurement['indices'], self.measurement['indices'])
        self.assertEqual(preview['sha256'], self.preview['sha256'])
        receipt = json.loads((directory/'import_receipt.json').read_bytes())
        self.assertEqual(receipt['package_sha256'], hashlib.sha256(raw).hexdigest())
        for name, content in self.members.items(): self.assertEqual((directory/name).read_bytes(), content)
        again = self.fx.output/'again.zip'; self.export(report, again, measurement)
        reopened, _, restored = import_result(again, self.output)
        self.assertNotEqual(reopened['result_path'], report['result_path'])
        self.assertEqual(restored, measurement)
        self.assertEqual(self.package.read_bytes(), raw)
        for path, data in self.originals.items(): self.assertEqual(path.read_bytes(), data)

    def test_unknown_traversal_duplicate_symlink_and_oversized_member_rejected(self):
        for name in ('../outside.txt', '/absolute.txt', 'cloud.ply', 'C:/cloud.ply'):
            with self.subTest(name=name):
                self.rewrite({})
                with zipfile.ZipFile(self.package,'a') as archive: archive.writestr(name,b'other')
                with self.assertRaises(ValueError): import_result(self.package,self.output)
                self.clean_output()
        self.rewrite({})
        values=dict(self.members)
        with zipfile.ZipFile(self.package,'w') as archive:
            for name,raw in values.items():
                info=zipfile.ZipInfo(name); info.create_system=3
                info.external_attr=(0o120777 if name=='cloud.ply' else 0o100600)<<16
                archive.writestr(info,raw)
        with self.assertRaisesRegex(ValueError,'类型'): import_result(self.package,self.output)
        self.rewrite({})
        with patch.dict(LIMITS,{'cloud.ply':1}):
            with self.assertRaisesRegex(ValueError,'大小'): import_result(self.package,self.output)
        self.clean_output()

    def test_hash_and_report_references_and_geometry_mismatch_do_not_publish(self):
        self.rewrite({'cloud.ply':self.members['cloud.ply']+b'bad'},rehash=False)
        with self.assertRaises(ValueError): import_result(self.package,self.output)
        for edit in (dict(ply_path='C:/other.ply'),dict(ply_relative_path='../cloud.ply'),dict(accepted_frames=999)):
            portable=json.loads(self.members['report.json']); portable.update(edit)
            self.rewrite({'report.json':encode(portable)})
            with self.assertRaises(ValueError): import_result(self.package,self.output)
            self.clean_output()
        # Well-formed member size but wrong digest must fail extraction.
        cloud=self.members['cloud.ply'].replace(b'210',b'211')
        if cloud==self.members['cloud.ply']: cloud=bytes([self.members['cloud.ply'][0]^1])+self.members['cloud.ply'][1:]
        self.rewrite({'cloud.ply':cloud},rehash=False)
        with self.assertRaisesRegex(ValueError,'SHA256'): import_result(self.package,self.output)
        self.clean_output()

    def test_measurement_claims_must_match_cloud_and_legacy_notice_survives(self):
        for edit in (dict(distance_mm=99999),dict(indices=[-1,1]),dict(units='m'),dict(points_mm=[[0,0,0],[1,2,3]])):
            measure=json.loads(self.members['measurement.json']); measure.update(edit)
            self.rewrite({'measurement.json':encode(measure)})
            with self.assertRaises(ValueError): import_result(self.package,self.output)
            self.clean_output()
        source=Path(self.report['result_path']); value=json.loads(source.read_bytes()); value.pop('ply_sha256')
        source.write_bytes(encode(value)); report,_=load_result(source)
        legacy=self.fx.output/'legacy.zip'; self.export(report,legacy)
        imported,_,measurement=import_result(legacy,self.output)
        self.assertIsNone(measurement); self.assertEqual(imported['viewer_source_integrity'],'legacy_without_hash')
        self.assertIn('打包前',imported['viewer_notice'])

    def test_cancel_disk_failure_and_publish_failure_remove_only_private_temporary_files(self):
        for phase in ('核对结果包文件','解包并核对：cloud.ply','读取点云并核对完整性','结果包核对完成，正在保存'):
            event=Event()
            def progress(done,total,message):
                if message==phase: event.set()
            with self.subTest(phase=phase),self.assertRaises(TaskCancelled):
                import_result(self.package,self.output,cancel_event=event,on_progress=progress)
            self.clean_output()
        with patch('scanner_app.result_import.capacity_snapshot',return_value=dict(enough=False,free_bytes=0)):
            with self.assertRaisesRegex(OSError,'空间不足'): import_result(self.package,self.output)
        with patch('scanner_app.result_import.os.rename',side_effect=OSError('disk disconnected')):
            with self.assertRaises(OSError): import_result(self.package,self.output)
        self.clean_output()

    def test_changed_package_before_commit_and_duplicate_json_rejected(self):
        def progress(done,total,message):
            if message=='结果包核对完成，正在保存':
                with self.package.open('ab') as writer: writer.write(b'changed')
        with self.assertRaisesRegex(ValueError,'变化'): import_result(self.package,self.output,on_progress=progress)
        self.clean_output()
        raw=self.members['manifest.json']; self.rewrite({'manifest.json':raw[:-1]+b',"units":"mm"}'},rehash=False)
        with self.assertRaisesRegex(ValueError,'重复'): import_result(self.package,self.output)
        self.clean_output()

    def test_qt_import_preserves_previous_on_failure_and_restores_measurement_on_success(self):
        page=ReconstructionPage(); page.show_result(self.report,self.preview)
        original=page.result; points=page.preview.points
        try:
            self.rewrite({'cloud.ply':b'broken'})
            self.assertTrue(page.import_package(self.package,output_root=self.output)); self.wait(page)
            self.assertIs(page.result,original); self.assertIs(page.preview.points,points)
            self.assertIn('未载入',page.status.text()); self.clean_output()
            self.rewrite({}); page.import_package(self.package,output_root=self.output); self.wait(page)
            self.assertIn('已恢复',page.status.text()); self.assertTrue(page.measure_button.isChecked())
            self.assertEqual(page.preview.selection,[0,1]); self.assertEqual(page.measurement['indices'],self.measurement['indices'])
            self.assertTrue(page.import_result_button.isEnabled())
            page.copy_measurement(); self.assertEqual(json.loads(self.app.clipboard().text())['reconstruction_report'],page.result['result_path'])
        finally: page.close()

    def test_qt_close_cancels_live_import_and_preserves_previous_result(self):
        page=ReconstructionPage(); page.show_result(self.report,self.preview)
        previous=page.result; entered,release=Event(),Event()
        real_import=import_result
        def held(*args,**kwargs):
            entered.set(); release.wait(4); return real_import(*args,**kwargs)
        try:
            with patch('scanner_app.result_import.import_result',side_effect=held):
                page.import_package(self.package,output_root=self.output); self.assertTrue(entered.wait(2))
                self.assertFalse(page.import_result_button.isEnabled()); self.assertFalse(page.import_package(self.package,output_root=self.output))
                page.set_closing(); self.assertIsNotNone(page.worker); release.set(); self.wait(page)
            self.assertIs(page.result,previous); self.assertIn('取消',page.status.text()); self.clean_output()
        finally: release.set(); page.close()

    def test_prior_import_survives_failed_new_import_and_real_button_selects_zip(self):
        page=ReconstructionPage()
        try:
            with patch('scanner_app.reconstruction_page.ROOT',self.fx.output), patch(
                    'scanner_app.reconstruction_page.QFileDialog.getOpenFileName',return_value=(str(self.package),'结果包 (*.zip)')):
                page.import_result_button.click(); self.wait(page)
            saved=Path(page.result['result_path']).parent
            original={p:p.read_bytes() for p in saved.iterdir()}
            previous=page.result
            self.package.write_bytes(b'not a zip')
            page.import_package(self.package,output_root=saved.parent); self.wait(page)
            self.assertIn('ZIP 损坏',page.status.text()); self.assertIs(page.result,previous)
            self.assertEqual(list(saved.parent.iterdir()),[saved])
            for path,content in original.items(): self.assertEqual(path.read_bytes(),content)
        finally: page.close()


if __name__=='__main__': unittest.main()
