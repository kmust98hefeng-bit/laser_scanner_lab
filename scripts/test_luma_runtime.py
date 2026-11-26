"""Data isolation and startup behavior in source and frozen installations."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import luma_runtime as runtime


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_frozen_resources_and_data_are_separate(self):
        with patch.object(sys, 'frozen', True, create=True), patch.object(sys, '_MEIPASS', str(self.root / 'program'), create=True), \
                patch.dict(os.environ, {'LOCALAPPDATA': str(self.root / 'local'), 'LUMA_DATA_DIR': ''}):
            self.assertEqual(runtime.resource_root(), (self.root / 'program').resolve())
            self.assertEqual(runtime.data_root(), (self.root / 'local' / 'LumaScanner').resolve())
            with patch.dict(os.environ, {'LUMA_DATA_DIR': str(self.root / 'existing')}):
                self.assertEqual(runtime.data_root(), (self.root / 'existing').resolve())

    def test_new_directory_stays_locked_existing_commissioning_and_raw_unchanged(self):
        runtime.initialize_data(self.root)
        guard = self.root / 'configs' / 'turntable_motion_guard.json'
        value = json.loads(guard.read_text(encoding='utf-8'))
        self.assertTrue(value['locked'])
        self.assertNotIn('verified_pc_motion', value)
        guard.write_bytes(b'preserve exact existing commissioning')
        captures = self.root / 'captures'
        captures.mkdir()
        raw = captures / 'raw.png'
        raw.write_bytes(b'raw')
        runtime.initialize_data(self.root)
        self.assertEqual(guard.read_bytes(), b'preserve exact existing commissioning')
        self.assertEqual(raw.read_bytes(), b'raw')

    def test_explicit_relative_data_directory_is_rejected(self):
        with patch.dict(os.environ, {'LUMA_DATA_DIR': 'relative'}):
            with self.assertRaisesRegex(ValueError, '绝对路径'):
                runtime.data_root()

    def test_settings_replace_is_atomic_and_preserves_other_fields(self):
        path = self.root / 'configs' / 'workbench.json'
        runtime.save_preferences(path, dict(sdk_path='existing sdk', theme='light'))
        original = path.read_bytes()
        with patch('luma_runtime.os.replace', side_effect=OSError('write failure')):
            with self.assertRaises(OSError):
                runtime.save_preferences(path, dict(theme='dark'))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.glob('*.tmp')), [])
        runtime.save_preferences(path, dict(theme='dark'))
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), dict(sdk_path='existing sdk', theme='dark'))

    def test_damaged_settings_are_not_silently_overwritten(self):
        path = self.root / 'workbench.json'
        path.write_bytes(b'{partial')
        with self.assertRaises(ValueError):
            runtime.save_preferences(path, dict(theme='dark'))
        self.assertEqual(path.read_bytes(), b'{partial')

    def test_other_mode_keeps_data_directory_and_uses_executable_when_frozen(self):
        with patch.object(sys, 'frozen', True, create=True):
            command = runtime.launch_command(True, 'dark', self.root)
        self.assertEqual(command, [sys.executable, '--data-dir', str(self.root), '--theme', 'dark', '--demo'])
        with patch.object(sys, 'frozen', False, create=True):
            command = runtime.launch_command(False, 'light', self.root)
        self.assertIn(str(runtime.resource_root() / 'scripts' / 'scanner_workbench.py'), command)
        self.assertNotIn('--demo', command)

    def test_startup_failure_log_needs_no_gui_imports(self):
        path = runtime.write_startup_error('missing GUI dependency', self.root)
        self.assertTrue(path.is_relative_to(self.root))
        self.assertIn('missing GUI dependency', path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
