"""Scoped P3-18 HOLD diagnostic. The normal Pr stop path stays unchanged."""
import struct
import time

import p100s_pr_stage as pr


HOLD = 1 << 2


class HoldPrDrive(pr.FinitePrDrive):
    def write(self, address, value):
        if (address, value) != (pr.PR_FORCE, HOLD):
            return super().write(address, value)
        request = struct.pack('>BBHH', 1, 6, address, value)
        request += struct.pack('<H', pr.crc16(request))
        if self.exchange(request) != request or self.read(address)[0] != value:
            raise RuntimeError('Pr HOLD ACK or readback mismatch')


def check_zero_hold(drive, log, report, cancel):
    initial = pr.inspect(drive)
    pr.require_configuration(initial, staged=True, position_gain=40, speed_integral_ms=300)
    before = initial['monitor']
    pr.require_idle_position_target(before)
    if (before['mode'] != 0 or not pr.has_disabled_outputs(before) or initial['pa'][23] != 6
            or drive.read(34, 2) != [14, 65522] or cancel.is_set() or log.error):
        raise RuntimeError('Zero HOLD requires disabled position mode and the protected profile')
    origin = pr.encoder_count(before)
    report.update(status='started', before=initial, samples=[])

    def observe(phase, enabled):
        if cancel.is_set() or log.error:
            raise RuntimeError('Zero HOLD check cancelled')
        sample = drive.monitor()
        delta = pr.signed16((pr.encoder_count(sample) - origin) & 0xffff)
        row = {**sample, 'phase': phase, 'encoder_delta': delta}
        report['samples'].append(row)
        log.event('pr_hold_zero_feedback', **row)
        pr.require_still(sample)
        pr.require_idle_position_target(sample)
        if (sample['mode'] != 0 or abs(delta) > 16 or bool(sample['outputs'] & 8) != enabled
                or sample['raw'][3:5] != before['raw'][3:5]):
            raise RuntimeError('Position or enable state changed unexpectedly during zero HOLD check')

    try:
        drive.write(53, 1)
        observe('before_hold', True)
        if drive.read(0x200, 26) != initial['pr'] or drive.read(pr.PR_FORCE)[0]:
            raise RuntimeError('Pr preset or trigger changed before zero HOLD')
        drive.write(pr.PR_FORCE, HOLD)
        report['assert_readback'] = HOLD
        for _ in range(3):
            observe('hold_asserted', True)
        drive.write(pr.PR_FORCE, 0)
        report['release_readback'] = 0
        for _ in range(3):
            observe('hold_released', True)
    finally:
        drive.write(53, 0)
        # Do not clear a possible HOLD if disabling did not read back.
        drive.write(pr.PR_FORCE, 0)
        report['after'] = pr.inspect(drive)
        pr.require_configuration(report['after'], staged=True, position_gain=40, speed_integral_ms=300)
        observe('disabled', False)
    report['status'] = 'zero_hold_readback_verified'


class HoldObservation:
    """Interrupt the verified rising Pr ramp, then observe one guarded release."""
    def __init__(self, report):
        self.report = report
        self.phase = 'before_hold'

    def observe(self, drive, samples, target_counts):
        last = samples[-1]
        elapsed = last['elapsed_s']
        if self.phase == 'before_hold':
            command = -last['command_delta_counts']
            if (len(samples) >= 2 and .36 <= elapsed <= .46
                    and -samples[-2]['command_delta_counts'] < command <= target_counts - 300
                    and last['encoder_delta'] <= -24 and samples[-2]['encoder_delta'] - last['encoder_delta'] >= 6):
                self.phase = 'hold_asserted'
                self.report.update(assert_requested_s=elapsed, encoder_at_assert_counts=last['encoder_delta'],
                                   command_at_assert_counts=last['command_delta_counts'])
                start = time.monotonic()
                drive.write(pr.PR_FORCE, HOLD)
                self.report['assert_readback'] = HOLD
                self.report['assert_verified_s'] = elapsed + time.monotonic() - start
            elif command >= target_counts or elapsed >= .46:
                raise RuntimeError('No verified reverse progress while the Pr ramp was still rising')
        elif self.phase == 'hold_asserted':
            held = [row for row in samples[-3:] if row['hold_phase'] == self.phase]
            if len(held) == 3 and all(row['speed_rpm'] == 0 and abs(row['encoder_estimated_motor_rpm']) <= .10 for row in held):
                encoder = [row['encoder_delta'] for row in held]
                if max(encoder) - min(encoder) <= 12:
                    self.report.update(hold_still=True, held_encoder_counts=last['encoder_delta'],
                                       held_command_counts=last['command_delta_counts'],
                                       held_window_s=elapsed - held[0]['elapsed_s'], release_requested_s=elapsed)
                    self.phase = 'hold_released'
                    start = time.monotonic()
                    drive.write(pr.PR_FORCE, 0)
                    self.report['release_readback'] = 0
                    self.report['release_verified_s'] = elapsed + time.monotonic() - start
            if self.phase == 'hold_asserted' and elapsed - self.report['assert_requested_s'] >= .8:
                raise RuntimeError('HOLD did not establish a verified stationary window')
        else:
            encoder = self.report['held_encoder_counts'] - last['encoder_delta']
            command = self.report['held_command_counts'] - last['command_delta_counts']
            if encoder >= 24 or command >= 32 or last['speed_rpm'] < 0:
                self.report.update(resumed=True, release_encoder_advance_counts=encoder,
                                   release_command_advance_counts=command, observation_ended_s=elapsed)
                return True
            if elapsed - self.report['release_verified_s'] >= .45:
                self.report.update(resumed=False, release_encoder_advance_counts=encoder,
                                   release_command_advance_counts=command, observation_ended_s=elapsed)
                return True
        return False
