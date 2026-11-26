"""Connection loss must not leave old safe-state feedback on the operator display."""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.device_health import stage_connection_issue, stage_connection_text
from scanner_app.services import StageWorker


class DeviceHealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_disconnect_does_not_claim_old_alarm_or_stop_and_preserves_evidence(self):
        worker = StageWorker(True)
        worker.poll()
        before = worker.snapshot()
        messages = []
        worker.message.connect(lambda *args: messages.append(args))
        for _ in range(3):
            worker.communication_failure(RuntimeError('No complete CRC-valid reply'))
        state = worker.snapshot()
        for key in ('speed_rpm', 'alarm', 'software_enable', 'raw', 'outputs', 'mode'):
            self.assertIsNone(state[key])
        self.assertFalse(state['verified_trial_ready'])
        self.assertFalse(state['mode_switch_ready'])
        self.assertEqual(state['communication_failures'], 3)
        self.assertEqual(state['last_feedback_utc'], before['last_feedback_utc'])
        self.assertEqual(state['last_good_feedback']['alarm'], 0)
        self.assertEqual(len(messages), 1)
        worker.poll(full=False)
        self.assertTrue(worker.snapshot()['feedback_valid'])
        self.assertEqual(worker.snapshot()['communication_failures'], 0)
        self.assertEqual(len(messages), 2)
        worker.poll()
        self.assertEqual(len(messages), 2)

    def test_recovery_requires_parameters_even_on_lightweight_poll(self):
        worker = StageWorker(True)
        worker.poll()
        worker.communication_failure(RuntimeError('No complete CRC-valid reply'))
        worker.demo = False
        worker.read_only = True
        worker.drive = Mock()
        worker.drive.monitor.return_value = dict(speed_rpm=0, alarm=0, raw=[0] * 21)
        worker.drive.read.side_effect = RuntimeError('parameter read failed')
        with self.assertRaisesRegex(RuntimeError, 'parameter read failed'):
            worker.poll(full=False)
        self.assertFalse(worker.snapshot()['feedback_valid'])
        self.assertIsNone(worker.snapshot()['alarm'])
        worker.drive.write.assert_not_called()

    def test_parameter_read_failure_invalidates_feedback_but_cancel_does_not(self):
        worker = StageWorker(True)
        worker.poll()
        worker.demo = False
        worker.connected = True
        worker.drive = Mock()
        worker.drive.read.side_effect = RuntimeError('No complete CRC-valid reply')
        worker.read_parameters()
        self.assertFalse(worker.snapshot()['feedback_valid'])
        worker.demo = True
        worker.poll()
        worker.demo = False
        worker.quit_event.set()
        worker.read_parameters()
        self.assertTrue(worker.snapshot()['feedback_valid'])

    def test_guidance_does_not_invent_a_specific_cause(self):
        issue = stage_connection_issue("could not open port 'COM3': PermissionError(13, '拒绝访问。')")
        self.assertEqual(issue['code'], 'port_access_denied')
        text = stage_connection_text({'error': 'No complete CRC-valid reply'})
        self.assertIn('尚无有效反馈', text)
        self.assertIn('9600', text)
        self.assertNotIn('已停稳', text)

    def test_both_pages_mask_stale_safe_feedback(self):
        from scanner_app.window import Workbench
        with patch('scanner_app.services.CameraWorker.start'), patch.object(StageWorker, 'start'), \
                patch.object(StageWorker, 'submit'), patch('scanner_app.window.Workbench.save_preferences'):
            window = Workbench(False)
            try:
                window.stage.state.emit(dict(connected=True, error='No complete CRC-valid reply',
                                           speed_rpm=0, alarm=0, software_enable=0,
                                           verified_trial_ready=True, busy=False))
                self.assertEqual(window.stage_alarm_label.text(), '报警状态未知')
                self.assertIn('—', window.stage_speed_label.text())
                self.assertIn('未收到有效设备回复', window.stage_note.text())
                self.assertIn('未收到有效设备回复', window.servo_monitor.status.text())
                self.assertFalse(window.stage_move_button.isEnabled())
                self.assertTrue(window.stage_stop_button.isEnabled())
            finally:
                window.close()


if __name__ == '__main__':
    unittest.main()
