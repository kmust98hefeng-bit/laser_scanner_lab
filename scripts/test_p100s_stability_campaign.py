"""Exercise the actual campaign and stop sequencing without a serial device."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import p100s_internal_speed as speed
import p100s_stability_campaign as campaign
from test_p100s_internal_speed import Drive
from test_p100s_jog import Clock, Log


class Motor(Drive):
    def __init__(self, clock, reverse_overspeed=False):
        super().__init__()
        self.reg.update(campaign.BASELINE)
        self.reg[6] = 450
        self.clock = clock
        self.encoder = 0.0
        self.reverse_overspeed = reverse_overspeed

    def monitor(self):
        self.clock.sleep(.08)
        sample = super().monitor()
        rpm = sample['speed_rpm']
        if rpm < 0 and self.reverse_overspeed:
            rpm = -9
        self.encoder += rpm / 60 * 131072 * .10
        count = int(self.encoder) % 131072
        sample.update(speed_rpm=rpm, outputs=26 if self.reg[53] else 18,
                      raw=[0] * 8, encoder_words=[count & 0xffff, count >> 16])
        return sample


class CampaignTests(unittest.TestCase):
    def test_short_pr_permission_does_not_replace_baud_specific_stop_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiments = root / 'experiments'
            experiments.mkdir()
            (experiments / 'site.md').write_text('fixture', encoding='utf-8')
            guard = root / 'guard.json'
            commissioning = {key: 'experiments/site.md' for key in (
                'protective_earth_record', 'independent_link_loss_stop_record', 'base_mount_record')}
            commissioning.update(small_pr_step_allowed=True, independent_link_loss_stop_verified_bauds=[9600])
            guard.write_text(json.dumps({'automatic_trial': commissioning}), encoding='utf-8')
            with patch.object(campaign, 'ROOT', root), patch.object(campaign, 'GUARD', guard):
                self.assertEqual(len(campaign.commissioning_records(require_mount=True, small_pr_step=True)), 3)
                with self.assertRaisesRegex(RuntimeError, 'not verified at 38400 baud'):
                    campaign.commissioning_records(require_mount=True, small_pr_step=True, motion_baud=38400)

    def run_offline(self, reverse_overspeed=False):
        clock = Clock()
        drive = Motor(clock, reverse_overspeed)
        log = Log()
        log.error = None
        report = {'trials': [], 'commissioning_records': {'offline': 'fixture'}}
        with patch.object(speed, 'time', clock), patch.object(
            campaign, 'commissioning_records', return_value=report['commissioning_records']
        ):
            campaign.run_campaign(drive, log, report)
        self.assertEqual(drive.read(53), [0])
        self.assertEqual(drive.read(24), [0])
        self.assertEqual(drive.read(23), [10])
        return report

    def test_long_trials_start_after_six_verified_short_trials(self):
        report = self.run_offline()
        self.assertEqual(report['status'], 'motor_feedback_campaign_passed')
        observed = [(trial['result']['requested_motor_rpm'], trial['result']['requested_seconds'])
                    for trial in report['trials']]
        self.assertEqual(observed, [(5, 4), (-5, 4)] * 3 + [(5, 8), (-5, 8)])
        self.assertTrue(all(trial['assessment']['passed'] for trial in report['trials']))

    def test_first_overspeed_terminates_campaign_and_verifies_stop(self):
        report = self.run_offline(reverse_overspeed=True)
        self.assertEqual(report['status'], 'campaign_stopped_after_failed_trial')
        self.assertEqual(len(report['trials']), 2)
        failed = report['trials'][-1]
        self.assertFalse(failed['assessment']['passed'])
        self.assertIn('overspeed', failed['result']['error'])
        self.assertTrue(failed['result']['cleanup_stop']['confirmed'])

    def test_filter_comparison_restores_original_after_failed_motion(self):
        clock = Clock()
        drive = Motor(clock, reverse_overspeed=True)
        drive.reg[6] = 150
        log = Log()
        log.error = None
        report = {'trials': [], 'commissioning_records': {'offline': 'fixture'}}
        with patch.object(speed, 'time', clock), patch.object(
            campaign, 'commissioning_records', return_value=report['commissioning_records']
        ):
            campaign.compare_filter(drive, log, report)
        self.assertEqual(report['status'], 'campaign_stopped_after_failed_trial')
        self.assertEqual(report['trials'][0]['assessment']['profile'][7], 80)
        self.assertEqual(drive.read(7), [100])
        self.assertEqual(drive.read(53), [0])

    def test_four_rpm_diagnostic_stops_before_extension_on_short_failure(self):
        clock = Clock()
        drive = Motor(clock, reverse_overspeed=True)
        drive.reg[6] = 150
        log = Log()
        log.error = None
        report = {'trials': [], 'commissioning_records': {'offline': 'fixture'}}
        with patch.object(speed, 'time', clock), patch.object(
            campaign, 'commissioning_records', return_value=report['commissioning_records']
        ):
            campaign.compare_profile(drive, log, report, {6: 450, 5: 450},
                                     reference=4, settling_diagnostic=True)
        observed = [(trial['result']['requested_motor_rpm'], trial['result']['requested_seconds'])
                    for trial in report['trials']]
        self.assertEqual(observed, [(4, 4), (-4, 4)])
        self.assertEqual(report['status'], 'campaign_stopped_after_failed_trial')
        self.assertEqual(drive.read(5, 2), [300, 150])
        self.assertEqual(drive.read(53), [0])


if __name__ == '__main__':
    unittest.main()
