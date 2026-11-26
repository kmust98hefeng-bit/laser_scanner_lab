"""Read, stage or check a zero-displacement P100S internal position profile.

YX-P100S manual pp. 46, 66, 87–89. Only the separate zero-trigger check enables
the drive, with all eight Pr displacements verified zero before enable.
"""
import argparse
from datetime import datetime, timezone
import json
import struct
import time
import uuid

from p100s_fault_snapshot import ReadOnlyDrive
from p100s_alarm_recovery import clear_overspeed, record_overspeed_recovery
from p100s_jog import Journal, RtuDrive, crc16, require_still, signed16
from p100s_stability_campaign import BASELINE, ROOT, commissioning_records


PROFILE = {0x200: 1, 0x204: 4, 14: 3, 4: 0}
ORIGINAL = {0x200: 0, 0x204: 1000, 14: 0, 4: 1}
PR_FORCE = 0x112
PR_STEP = 0x203
PR_SPEED = 0x204
POSITION_FILTER = 19
POSITION_FILTER_TYPE = 100
EXPONENTIAL_POSITION_FILTER = 1
POSITION_FEEDFORWARD = 101
TEST_FEEDFORWARD_GAIN = 10
BASE_FEEDFORWARD_FILTER = 100
BASE_POSITION_FILTER = 100
INTERMEDIATE_POSITION_FILTER = 700
TEST_POSITION_FILTER = 1000
LOW_FILTERED_POSITION_GAIN = 20
HIGHER_SHORT_POSITION_GAIN = 50
LOW_FILTERED_SPEED_GAIN = 150
HIGHER_SHORT_SPEED_GAIN = 350
BASE_SPEED_FEEDBACK_FILTER = BASELINE[8]
TEST_SPEED_FEEDBACK_FILTER = 125
BASE_ACCELERATION_MS = BASELINE[40]
TEST_ACCELERATION_MS = 10000
INTERMEDIATE_SHORT_INTEGRAL = 225
STEP_PULSES = 1250
SMALL_STEP_PULSES = 256
SHORTER_STEP_PULSES = 192
PROBE_STEP_PULSES = 64
PROBE_STEP_WORD = (-PROBE_STEP_PULSES) & 0xffff
EXPANDED_STEP_PULSES = 512
WIDE_STEP_PULSES = 1024
SHORT_STEP_OPTIONS = (SHORTER_STEP_PULSES, SMALL_STEP_PULSES, EXPANDED_STEP_PULSES, WIDE_STEP_PULSES)
SHORT_STEP_WORDS = {0, *(p & 0xffff for n in SHORT_STEP_OPTIONS for p in (n, -n))}
COIN_OUTPUT = 1 << 2  # DO3 is configured as COIN in the verified Pr profile.
INDEX_PULSES = range(64, SMALL_STEP_PULSES + 1)
INDEX_TOLERANCE = 96
ORIGINAL_TORQUE = {34: 70, 35: 65236}  # PA35 is signed -300 in a Modbus word.
TORQUE_CAPS = (12, 13, 14)
SHORT_TORQUE_LIMITS = {34: 14, 35: (-14) & 0xffff}
REVERSE_TORQUE_COMPARISON = {34: 14, 35: (-15) & 0xffff}


def following_error(sample):
    low, high = sample['raw'][5:7]
    word = low | high << 16
    return (word + 2**31) % 2**32 - 2**31


def encoder_count(sample):
    low, high = sample['encoder_words']
    return low | high << 16


def short_pr_lag_stop(samples, direction, target_counts):
    """Additional early-stop checks for the coupled 192-pulse diagnostic."""
    recent = samples[-3:]
    if len(recent) != 3 or not .15 <= recent[-1]['elapsed_s'] - recent[0]['elapsed_s'] <= .35:
        return None
    commands = [direction * row['command_delta_counts'] for row in recent]
    encoder = [row['encoder_delta'] for row in recent]
    travel = max(encoder) - min(encoder)
    errors = [direction * following_error(row) for row in recent]
    if commands[0] < commands[1] < commands[2] and commands[2] - commands[0] >= 256:
        if travel <= 8 and errors[-1] >= target_counts / 2:
            return 'Pr command advanced while the encoder was nearly stationary'
    # Previous successful steps were still catching up ~0.66 s after command completion.
    # Allow that transient. At the next sample (~0.75 s), both had closed most of the gap.
    endpoint = next((row['elapsed_s'] for row in samples
                     if direction * row['command_delta_counts'] >= target_counts), None)
    if (endpoint is not None and recent[-1]['elapsed_s'] - endpoint >= .72
            and min(errors) >= target_counts / 2 and travel <= target_counts / 5):
        return 'Pr encoder still lagged substantially after the command finished'
    return None


def require_idle_position_target(sample):
    if abs(following_error(sample)) > 32:
        raise RuntimeError('Residual position error is too large for a safe enable')


def has_disabled_outputs(sample):
    # In position mode, the configured DO3/COIN may be on at zero following error.
    return sample['outputs'] == 18 or (sample['mode'] == 0 and sample['outputs'] == 22)


class StageDrive(RtuDrive):
    def write(self, address, value):
        if address not in PROFILE or value not in (PROFILE[address], ORIGINAL[address]):
            raise ValueError('Outside the zero-displacement Pr configuration')
        if self.read(53)[0] or self.read(24)[0]:
            raise RuntimeError('Nonzero enable or speed reference')
        sample = self.monitor()
        require_still(sample)
        if sample['outputs'] & 8:
            raise RuntimeError('Brake output is active')
        request = struct.pack('>BBHH', 1, 6, address, value)
        request += struct.pack('<H', crc16(request))
        if self.exchange(request) != request or self.read(address)[0] != value:
            raise RuntimeError(f'Write ACK or readback mismatch at {address:#x}')


def inspect(drive):
    if drive.read(71, 3) != [1, 96, 0]:
        raise RuntimeError('Unexpected communication fingerprint')
    addresses = (*BASELINE, 6, 9, 11, 14, 15, 18, 62)
    parameters = {a: drive.read(a)[0] for a in addresses}
    pr = drive.read(0x200, 26)
    return {'pa': parameters, 'pr': pr, 'physical_inputs': drive.read(0x100, 15),
            'forced_inputs': drive.read(0x10f, 5), 'virtual_inputs': drive.read(0x11e, 2),
            'physical_outputs': drive.read(0x114, 5),
            'monitor': drive.monitor()}


def require_configuration(snapshot, staged, allow_alarm=False, step_word=0, position_gain=80, smoothing_ms=0,
                          pr_speed=4, speed_integral_ms=150, speed_gain=300,
                          speed_feedback_filter=BASE_SPEED_FEEDBACK_FILTER, acceleration_ms=BASE_ACCELERATION_MS):
    pr = snapshot['pr']
    expected_pr = [0, 1] + [0, 0, 1000] * 8
    expected_pa = {**BASELINE, 5: speed_gain, 6: speed_integral_ms, 8: speed_feedback_filter, 9: position_gain, 11: 10000,
                   14: 0, 15: 0, 18: 0, 40: acceleration_ms, 42: smoothing_ms, 62: 4}
    if (snapshot['pa'].get(21), snapshot['pa'].get(23)) == (4, 6):
        expected_pa.update({21: 4, 23: 6})
    if staged:
        expected_pa.update({4: 0, 14: 3})
        expected_pr[0] = 1
        expected_pr[3] = step_word
        expected_pr[4] = pr_speed
    if (snapshot['pa'] != expected_pa or pr != expected_pr or snapshot['physical_inputs'] != [1, 2, 3, 4] + [0] * 11
            or snapshot['forced_inputs'] != [0] * 5 or snapshot['virtual_inputs'] != [0, 0]
            or snapshot['physical_outputs'] != [18, 3, 5, 8, 18]):
        raise RuntimeError('Unexpected Pr, PA, or input configuration')
    sample = snapshot['monitor']
    require_still({**sample, 'alarm': 0} if allow_alarm else sample)
    if sample['outputs'] & 8 or sample['mode'] not in (0, 1):
        raise RuntimeError('Drive is not in a verified disabled state')


def apply_profile(drive, log, report, restoring=False):
    before = inspect(drive)
    report['before'] = before
    log.event('pr_before_configuration', **before)
    if log.error:
        raise RuntimeError('Original configuration could not be logged')
    require_configuration(before, staged=restoring)
    if not restoring and before['monitor']['mode'] != 1:
        raise RuntimeError('Original running mode must be speed mode')
    target, rollback = (ORIGINAL, PROFILE) if restoring else (PROFILE, ORIGINAL)
    changed = []
    try:
        # Select the new runtime mode only after preparing and reading back its inputs.
        # On restore, select the original mode before restoring the dormant Pr settings.
        order = reversed(target) if restoring else target
        for address in order:
            changed.append(address)
            drive.write(address, target[address])
        after = inspect(drive)
        report['after'] = after
        require_configuration(after, staged=not restoring)
        report['status'] = 'configuration_restored' if restoring else 'zero_displacement_profile_staged'
    except BaseException:
        try:
            for address in reversed(changed):
                drive.write(address, rollback[address])
            report['rollback'] = inspect(drive)
            require_configuration(report['rollback'], staged=restoring)
        except Exception as exc:
            report['status'] = 'configuration_unverified'
            report['rollback_error'] = str(exc)
        raise


def soft_restart(drive, log, report, target_mode=0):
    before = inspect(drive)
    report['before'] = before
    require_configuration(before, staged=target_mode == 0)
    if not has_disabled_outputs(before['monitor']) or drive.read(60)[0] != 0:
        raise RuntimeError('Restart requires disabled outputs and an idle PA60')
    before_mode = before['monitor']['mode']
    before_error = following_error(before['monitor'])
    if before_mode == target_mode and (target_mode == 1 or abs(before_error) <= 32):
        raise RuntimeError('Requested mode is already idle')
    log.event('pr_before_soft_restart', **before)
    if log.error:
        raise RuntimeError('Could not log the disabled pre-restart state')

    # YX-P100S manual PA60: 1 restarts the controller. A reset can interrupt its ACK.
    request = struct.pack('>BBHH', 1, 6, 60, 1)
    request += struct.pack('<H', crc16(request))
    report['reset_attempted'] = True
    try:
        report['reset_ack_matched'] = drive.exchange(request) == request
    except (RuntimeError, OSError) as exc:
        report['reset_ack_error'] = str(exc)

    deadline = time.monotonic() + 15
    observations = []
    report['restart_observations'] = observations
    while time.monotonic() < deadline:
        try:
            if drive.read(71, 3) != [1, 96, 0]:
                raise RuntimeError('Unexpected post-restart fingerprint')
            sample = drive.monitor()
        except (RuntimeError, OSError) as exc:
            observations.append({'error': str(exc)})
            time.sleep(.2)
            continue
        observations.append(sample)
        require_still(sample)
        if sample['outputs'] & 8:
            raise RuntimeError('Enabled output appeared after restart')
        if sample['mode'] == target_mode and (target_mode == 1 or abs(following_error(sample)) <= 32):
            after = inspect(drive)
            report['after'] = after
            require_configuration(after, staged=target_mode == 0)
            if after['monitor']['mode'] != target_mode or not has_disabled_outputs(after['monitor']):
                raise RuntimeError('Requested disabled mode was not sustained after restart')
            if target_mode == 0:
                require_idle_position_target(after['monitor'])
            mode_name = 'position' if target_mode == 0 else 'speed'
            report['status'] = f'{mode_name}_mode_verified_after_soft_restart'
            return
        time.sleep(.2)
    report['after'] = inspect(drive)
    require_configuration(report['after'], staged=target_mode == 0)
    report['status'] = 'requested_mode_unverified_after_soft_restart'


class ZeroPrDrive(RtuDrive):
    stop_writes = RtuDrive.stop_writes | {(PR_FORCE, 0)}

    def write(self, address, value):
        if (address, value) not in ((PR_FORCE, 0), (PR_FORCE, 8), (53, 0), (53, 1)):
            raise ValueError('Outside the zero-displacement Pr trigger check')
        request = struct.pack('>BBHH', 1, 6, address, value)
        request += struct.pack('<H', crc16(request))
        if self.exchange(request) != request or self.read(address)[0] != value:
            raise RuntimeError(f'Write ACK or readback mismatch at {address:#x}')


def check_zero_trigger(drive, log, report):
    initial = inspect(drive)
    report['before'] = initial
    require_configuration(initial, staged=True)
    if initial['monitor']['mode'] != 0:
        raise RuntimeError('Configured position mode has not taken effect')
    require_idle_position_target(initial['monitor'])
    starting_encoder = initial['monitor']['encoder_words'][0]

    def monitor_zero():
        sample = drive.monitor()
        log.event('pr_zero_feedback', **sample)
        require_still(sample)
        delta = (sample['encoder_words'][0] - starting_encoder + 32768) % 65536 - 32768
        if sample['mode'] != 0 or abs(delta) > 32:
            raise RuntimeError('Position mode or stationary encoder qualification changed')
        return sample

    try:
        report['enable_sent'] = True
        drive.write(53, 1)
        report['enable_feedback'] = []
        for _ in range(5):
            report['enable_feedback'].append(monitor_zero())
            time.sleep(.1)
        if not report['enable_feedback'][-1]['outputs'] & 8:
            raise RuntimeError('Enabled output state was not observed')
        if (drive.read(0x200, 26) != initial['pr'] or drive.read(0x10f, 5) != [0] * 5
                or drive.read(0x11e, 2) != [0, 0]):
            raise RuntimeError('Zero displacement or selector baseline changed')
        report['trigger_sent'] = True
        drive.write(PR_FORCE, 8)
        monitor_zero()
        drive.write(PR_FORCE, 0)
        report['zero_feedback'] = [monitor_zero() for _ in range(3)]
        report['status'] = 'zero_trigger_readback_verified'
    finally:
        failed = []
        # Clearing CTRG removes the request, but does not cancel an accepted move.
        for address in (53, PR_FORCE):
            try:
                drive.write(address, 0)
            except Exception as exc:
                failed.append(str(exc))
        try:
            report['after'] = inspect(drive)
            require_configuration(report['after'], staged=True)
        except Exception as exc:
            failed.append(str(exc))
        if failed:
            report['status'] = 'stop_unverified'
            raise RuntimeError('Could not verify clearing Pr trigger and enable: ' + ', '.join(failed))


class FinitePrDrive(ZeroPrDrive):
    indexed_step = 0

    def write(self, address, value):
        if address not in (PR_STEP, PR_SPEED, 5, 6, 8, 9, POSITION_FILTER, POSITION_FILTER_TYPE,
                           POSITION_FEEDFORWARD, 40, 42, *ORIGINAL_TORQUE):
            return super().write(address, value)
        allowed = {PR_STEP: (0, -STEP_PULSES, STEP_PULSES, -PROBE_STEP_PULSES, *SHORT_STEP_OPTIONS,
                             *(-n for n in SHORT_STEP_OPTIONS)),
                   PR_SPEED: (2, 3, 4), 5: (LOW_FILTERED_SPEED_GAIN, 300, HIGHER_SHORT_SPEED_GAIN),
                   6: (150, INTERMEDIATE_SHORT_INTEGRAL, 300, 450),
                   8: (BASE_SPEED_FEEDBACK_FILTER, TEST_SPEED_FEEDBACK_FILTER),
                   9: (LOW_FILTERED_POSITION_GAIN, 40, HIGHER_SHORT_POSITION_GAIN, 80), 42: (0, 1000),
                   POSITION_FILTER: (BASE_POSITION_FILTER, INTERMEDIATE_POSITION_FILTER, TEST_POSITION_FILTER),
                   POSITION_FILTER_TYPE: (0, EXPONENTIAL_POSITION_FILTER),
                   POSITION_FEEDFORWARD: (0, TEST_FEEDFORWARD_GAIN),
                   40: (BASE_ACCELERATION_MS, TEST_ACCELERATION_MS),
                   34: (ORIGINAL_TORQUE[34], *TORQUE_CAPS, 15),
                   35: (ORIGINAL_TORQUE[35], *((-cap) & 0xffff for cap in (*TORQUE_CAPS, 15)))}[address]
        indexed_write = address == PR_STEP and value == self.indexed_step and abs(value) in INDEX_PULSES
        if ((value not in allowed and not indexed_write) or self.read(24)[0]
                or self.read(53)[0] or self.read(PR_FORCE)[0]):
            raise RuntimeError('Pr displacement and torque writes require a disabled drive and cleared trigger')
        sample = self.monitor()
        restoring_reverse_cap = (address == 35 and value == SHORT_TORQUE_LIMITS[35]
                                 and self.read(35)[0] == REVERSE_TORQUE_COMPARISON[35])
        reducing_configuration = (address, value) in ((PR_STEP, 0), (POSITION_FEEDFORWARD, 0)) or restoring_reverse_cap
        require_still({**sample, 'alarm': 0} if reducing_configuration else sample)
        if sample['mode'] != 0 or sample['outputs'] & 8:
            raise RuntimeError('Pr displacement write requires disabled position mode')
        if address == POSITION_FILTER:
            pr = self.read(0x200, 26)
            if any(pr[2::3]) or any(pr[3::3]) or self.read(POSITION_FILTER_TYPE)[0] != 0:
                raise RuntimeError('Position filter changes require zero Pr displacements and the baseline filter type')
            if value == INTERMEDIATE_POSITION_FILTER and (
                    pr[4] != 4 or self.read(23)[0] != 6 or self.read(34, 2) != list(SHORT_TORQUE_LIMITS.values())
                    or self.read(5, 2) != [300, 300] or self.read(9)[0] != 40):
                raise RuntimeError('Intermediate position filter requires the protected 4 rpm short-step profile')
        if (address, value) == (6, INTERMEDIATE_SHORT_INTEGRAL):
            pr = self.read(0x200, 26)
            if (pr[4] != 4 or any(pr[2::3]) or any(pr[3::3])
                    or self.read(23)[0] != 6 or self.read(34, 2) != [14, 65522]
                    or self.read(5)[0] != 300 or self.read(9)[0] != 40
                    or self.read(POSITION_FILTER)[0] != TEST_POSITION_FILTER or self.read(POSITION_FILTER_TYPE)[0] != 0):
                raise RuntimeError('PA6=225 requires the zero-target filtered 6 rpm, 14 percent profile')
        if (address, value) in ((8, TEST_SPEED_FEEDBACK_FILTER), (POSITION_FEEDFORWARD, TEST_FEEDFORWARD_GAIN),
                                (POSITION_FILTER_TYPE, EXPONENTIAL_POSITION_FILTER), (40, TEST_ACCELERATION_MS)):
            pr = self.read(0x200, 26)
            if (pr[4] != 4 or any(pr[2::3]) or any(pr[3::3]) or self.read(23)[0] != 6
                    or self.read(34, 2) != list(SHORT_TORQUE_LIMITS.values()) or self.read(5, 2) != [300, 150]
                    or self.read(9)[0] != 40 or self.read(POSITION_FILTER)[0] != TEST_POSITION_FILTER
                    or self.read(POSITION_FILTER_TYPE)[0] != 0):
                raise RuntimeError('Filter or feedforward changes require the zero-target 6 rpm, 14 percent profile')
            if address in (POSITION_FEEDFORWARD, POSITION_FILTER_TYPE, 40) and (
                    self.read(8)[0] != BASE_SPEED_FEEDBACK_FILTER
                    or self.read(POSITION_FEEDFORWARD, 2) != [0, BASE_FEEDFORWARD_FILTER]):
                raise RuntimeError('Trial requires the original speed feedback and feedforward settings')
        higher_gain = (address, value) in ((9, HIGHER_SHORT_POSITION_GAIN), (5, HIGHER_SHORT_SPEED_GAIN))
        if higher_gain or (address, value) in ((9, LOW_FILTERED_POSITION_GAIN), (5, LOW_FILTERED_SPEED_GAIN)):
            pr = self.read(0x200, 26)
            integral = self.read(6)[0]
            low_gain_hold = (address, value) == (9, LOW_FILTERED_POSITION_GAIN) and integral == 150
            if (pr[4] != 4 or any(pr[2::3]) or any(pr[3::3]) or (integral != 300 and not low_gain_hold)
                    or self.read(POSITION_FILTER)[0] != TEST_POSITION_FILTER or self.read(34, 2) != [14, 65522]):
                raise RuntimeError('Gain comparison requires the zero-target filtered profile')
            if (higher_gain or low_gain_hold) and self.read(23)[0] != 6:
                raise RuntimeError('Gain comparison requires the verified 6 rpm limit')
            if low_gain_hold and (self.read(5)[0] != 300 or self.read(8)[0] != BASE_SPEED_FEEDBACK_FILTER
                                  or self.read(POSITION_FILTER_TYPE)[0] != 0
                                  or self.read(POSITION_FEEDFORWARD, 2) != [0, BASE_FEEDFORWARD_FILTER]
                                  or self.read(40)[0] != BASE_ACCELERATION_MS):
                raise RuntimeError('Lower position gain comparison requires the baseline loop and ramp settings')
            if address == 5 and (self.read(9)[0] != 40 or self.read(POSITION_FILTER_TYPE)[0] != 0):
                raise RuntimeError('Speed gain comparison requires PA9=40 and the baseline filter type')
        word = value & 0xffff
        request = struct.pack('>BBHH', 1, 6, address, word)
        request += struct.pack('<H', crc16(request))
        if self.exchange(request) != request or self.read(address)[0] != word:
            raise RuntimeError(f'Pr write/readback mismatch at {address:#x}')


def check_finite_step(drive, log, report, direction, torque_limits=None, position_gain=80, smoothing_ms=0, pr_speed=4,
                      cancel_event=None, small_step=False, small_step_pulses=SMALL_STEP_PULSES, speed_integral_ms=150,
                      compare_position_filter=False, speed_gain=300, index_target=None, expected_origin=None,
                      on_sample=None, cancel_reason='Pr trial cancelled by the independent optical monitor',
                      hold_probe=None, settle_hold_s=0, startup_compare=False, trace_stop=False,
                      position_filter_word=TEST_POSITION_FILTER, speed_feedback_filter=BASE_SPEED_FEEDBACK_FILTER,
                      feedforward_gain=0, position_filter_type=0, acceleration_ms=BASE_ACCELERATION_MS):
    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(cancel_reason)

    check_cancel()
    before = inspect(drive)
    report['before'] = before
    require_configuration(before, staged=True, position_gain=position_gain, smoothing_ms=smoothing_ms,
                          pr_speed=pr_speed, speed_integral_ms=speed_integral_ms, speed_gain=speed_gain,
                          speed_feedback_filter=speed_feedback_filter, acceleration_ms=acceleration_ms)
    if before['monitor']['mode'] != 0 or direction not in (-1, 1):
        raise RuntimeError('Expected verified position mode and a single allowed direction')
    require_idle_position_target(before['monitor'])
    if on_sample is not None:
        on_sample(before['monitor'], 'pr_preflight')
    probe_step = index_target is None and small_step_pulses == PROBE_STEP_PULSES
    if probe_step and not (small_step and direction == -1 and expected_origin is not None and compare_position_filter
                           and before['pa'][23] == 6 and pr_speed == 4 and position_gain == 40 and speed_gain == 300
                           and speed_integral_ms == 150 and torque_limits == SHORT_TORQUE_LIMITS
                           and position_filter_word == TEST_POSITION_FILTER and hold_probe is None
                           and not startup_compare and settle_hold_s == .6 and trace_stop):
        raise ValueError('64-pulse probe requires the verified reverse short-step profile with stop telemetry')
    torque_comparison = torque_limits == REVERSE_TORQUE_COMPARISON
    torque_comparison_speed = (pr_speed, speed_integral_ms) in ((3, 150), (4, 150), (4, INTERMEDIATE_SHORT_INTEGRAL))
    if torque_comparison and not (small_step and direction == -1 and small_step_pulses == SHORTER_STEP_PULSES
                                  and index_target is None and expected_origin is not None and compare_position_filter
                                  and before['pa'][23] == 6 and torque_comparison_speed
                                  and position_gain == 40 and speed_gain == 300
                                  and hold_probe is None and not startup_compare
                                  and settle_hold_s == .6 and trace_stop):
        raise ValueError('Reverse 15 percent torque comparison requires a supported protected short step')
    short_torque_profile = torque_limits == SHORT_TORQUE_LIMITS or torque_comparison
    low_gain_hold = (position_gain == LOW_FILTERED_POSITION_GAIN and index_target is None
                     and small_step and direction == -1 and small_step_pulses == SHORTER_STEP_PULSES
                     and expected_origin is not None and compare_position_filter and before['pa'][23] == 6
                     and pr_speed == 4 and speed_gain == 300 and speed_integral_ms == 150
                     and torque_limits == SHORT_TORQUE_LIMITS and position_filter_word == TEST_POSITION_FILTER
                     and hold_probe is None and not startup_compare and settle_hold_s == .6 and trace_stop
                     and speed_feedback_filter == BASE_SPEED_FEEDBACK_FILTER and not (feedforward_gain or position_filter_type)
                     and acceleration_ms == BASE_ACCELERATION_MS)
    matched_position_gain = position_gain in (40, HIGHER_SHORT_POSITION_GAIN) or low_gain_hold
    if index_target is not None or expected_origin is not None:
        if (not small_step or not compare_position_filter or before['pa'][23] != 6
                or not matched_position_gain
                or speed_gain not in (300, HIGHER_SHORT_SPEED_GAIN) or not short_torque_profile):
            raise ValueError('Indexed moves require the 6 rpm filtered short-step torque profile')
    if expected_origin is not None and (index_target is not None or direction != -1
                                       or (small_step_pulses != SHORTER_STEP_PULSES and not probe_step)):
        raise ValueError('An indexed comparison must be a supported reverse short step')
    if position_gain == HIGHER_SHORT_POSITION_GAIN and expected_origin is None:
        raise ValueError('PA9=50 requires a verified start for the reverse 192-pulse comparison')
    if index_target is not None:
        offset = index_target - encoder_count(before['monitor'])
        small_step_pulses = round(direction * offset * 10000 / 131072)
        if small_step_pulses not in INDEX_PULSES:
            raise RuntimeError('Index target is outside the allowed direction or short-move range')
        report['index_target_count'] = index_target
    if expected_origin is not None:
        report['expected_origin_count'] = expected_origin
        if abs(encoder_count(before['monitor']) - expected_origin) > INDEX_TOLERANCE:
            raise RuntimeError('Stopped encoder is outside the requested start window')
    if small_step_pulses != SMALL_STEP_PULSES and (
            (index_target is None and small_step_pulses not in SHORT_STEP_OPTIONS and not probe_step) or not small_step
            or not matched_position_gain):
        raise ValueError('Nondefault short displacement requires a supported bounded short step')
    if small_step_pulses >= EXPANDED_STEP_PULSES and speed_integral_ms == 150:
        raise ValueError('The expanded short step requires a longer speed integral')
    if position_gain == LOW_FILTERED_POSITION_GAIN and not compare_position_filter:
        raise ValueError('PA9=20 requires the position filter comparison')
    if speed_gain != 300 and (speed_gain not in (LOW_FILTERED_SPEED_GAIN, HIGHER_SHORT_SPEED_GAIN)
                              or not compare_position_filter or position_gain != 40):
        raise ValueError('Speed gain comparison requires the filtered profile at PA9=40')
    if speed_gain == HIGHER_SHORT_SPEED_GAIN and expected_origin is None:
        raise ValueError('PA5=350 requires a verified start for the reverse 192-pulse comparison')
    if speed_integral_ms != 150 and (speed_integral_ms not in (INTERMEDIATE_SHORT_INTEGRAL, 300, 450) or not small_step
                                    or position_gain not in (LOW_FILTERED_POSITION_GAIN, 40, HIGHER_SHORT_POSITION_GAIN)):
        raise ValueError('The longer speed integral requires a supported bounded short step')
    short_integral_comparison = (small_step_pulses == SHORTER_STEP_PULSES and before['pa'][23] == 6
                                 and torque_limits == SHORT_TORQUE_LIMITS)
    if speed_integral_ms == 450 and (pr_speed != 4 or
                                     not (small_step_pulses == WIDE_STEP_PULSES or short_integral_comparison)):
        raise ValueError('PA6=450 requires a supported bounded comparison at 4 RPM')
    if pr_speed == 3 and not (torque_comparison or (small_step_pulses == WIDE_STEP_PULSES and speed_integral_ms == 300)):
        raise ValueError('3 RPM requires a supported bounded comparison')
    short_filter_comparison = (index_target is None and compare_position_filter and small_step_pulses == SHORTER_STEP_PULSES
                               and before['pa'][23] == 6 and direction == -1 and matched_position_gain
                               and speed_gain in (300, HIGHER_SHORT_SPEED_GAIN))
    feedback_comparison = (short_filter_comparison and small_step and expected_origin is not None
                           and position_gain == 40 and speed_gain == 300 and speed_integral_ms == 150 and pr_speed == 4
                           and position_filter_word == TEST_POSITION_FILTER and torque_limits == SHORT_TORQUE_LIMITS
                           and hold_probe is None and not startup_compare and settle_hold_s == .6 and trace_stop)
    if acceleration_ms != BASE_ACCELERATION_MS and not (
            acceleration_ms == TEST_ACCELERATION_MS and feedback_comparison
            and speed_feedback_filter == BASE_SPEED_FEEDBACK_FILTER and not (feedforward_gain or position_filter_type)):
        raise ValueError('PA40=10000 requires the protected reverse 192-pulse baseline')
    if position_filter_type and not (position_filter_type == EXPONENTIAL_POSITION_FILTER and feedback_comparison
                                     and speed_feedback_filter == BASE_SPEED_FEEDBACK_FILTER and not feedforward_gain):
        raise ValueError('PA100=1 requires the protected reverse 192-pulse step with original PA8 and PA101')
    if speed_feedback_filter != BASE_SPEED_FEEDBACK_FILTER and not (
            speed_feedback_filter == TEST_SPEED_FEEDBACK_FILTER and feedback_comparison):
        raise ValueError('PA8=125 requires the protected reverse 192-pulse step')
    if feedforward_gain:
        if not (feedforward_gain == TEST_FEEDFORWARD_GAIN and feedback_comparison
                and speed_feedback_filter == BASE_SPEED_FEEDBACK_FILTER):
            raise ValueError('PA101=10 requires the protected reverse 192-pulse step at the original PA8')
        if drive.read(POSITION_FEEDFORWARD, 2) != [feedforward_gain, BASE_FEEDFORWARD_FILTER]:
            raise RuntimeError('Feedforward gain or filter was not verified before enabling')
    forward_baseline_index = (position_filter_word == BASE_POSITION_FILTER and index_target is not None
                              and direction == 1 and small_step and small_step_pulses == SHORTER_STEP_PULSES
                              and compare_position_filter and before['pa'][23] == 6
                              and position_gain == 40 and speed_gain == 300 and speed_integral_ms == 300
                              and pr_speed == 4 and torque_limits == SHORT_TORQUE_LIMITS
                              and hold_probe is None and trace_stop)
    if position_filter_word != TEST_POSITION_FILTER and not forward_baseline_index and not (
            position_filter_word == INTERMEDIATE_POSITION_FILTER and short_filter_comparison and expected_origin is not None
            and pr_speed == 4 and position_gain == 40 and speed_gain == 300 and speed_integral_ms == 300
            and torque_limits == SHORT_TORQUE_LIMITS and hold_probe is None and not startup_compare
            and settle_hold_s == .6 and trace_stop):
        raise ValueError('Intermediate filter is restricted to the protected reverse 192-pulse step')
    integral_hold_comparison = not startup_compare and speed_integral_ms in (150, INTERMEDIATE_SHORT_INTEGRAL)
    if ((speed_integral_ms == INTERMEDIATE_SHORT_INTEGRAL or (compare_position_filter and integral_hold_comparison))
            and not (integral_hold_comparison and (short_filter_comparison or probe_step)
                     and expected_origin is not None and (position_gain == 40 or low_gain_hold)
                     and speed_gain == 300 and hold_probe is None and settle_hold_s == .6 and trace_stop)):
        raise ValueError('PA6=150/225 filtered hold requires the protected reverse 192-pulse step with stop telemetry')
    if startup_compare and not (short_filter_comparison and expected_origin is not None and position_gain == 40
                                and speed_gain == 300 and speed_integral_ms in (150, 300)
                                and hold_probe is None and not settle_hold_s):
        raise ValueError('Startup comparison requires matched filtered reverse 192-pulse trials')
    if compare_position_filter:
        if (not small_step or not (small_step_pulses == SMALL_STEP_PULSES or short_filter_comparison or probe_step
                                   or index_target is not None) or (pr_speed != 4 and not torque_comparison)
                or position_gain not in (LOW_FILTERED_POSITION_GAIN, 40, HIGHER_SHORT_POSITION_GAIN)
                or (speed_integral_ms != 300 and not (startup_compare or integral_hold_comparison)) or smoothing_ms
                or not short_torque_profile):
            raise ValueError('Position filter comparison requires the 4 RPM short-step torque profile')
        if (drive.read(POSITION_FILTER)[0] != position_filter_word
                or drive.read(POSITION_FILTER_TYPE)[0] != position_filter_type):
            raise RuntimeError('Position filter profile was not verified before enabling')
        report['position_filter_word'] = position_filter_word
        report['position_filter_type'] = position_filter_type
    pulses = small_step_pulses if small_step else STEP_PULSES
    step = direction * pulses
    expected_counts = pulses * 131072 // 10000
    tolerance = INDEX_TOLERANCE if index_target is not None or probe_step else 256 if small_step else 512
    reverse_margin, forward_margin = (256, 256) if probe_step else (512, 1024)
    speed_limit = 6 if small_step else 8
    report.update(step_pulses=step, pr_speed_rpm=pr_speed, target_encoder_delta=direction * expected_counts,
                  software_speed_limit_rpm=speed_limit, speed_integral_ms=speed_integral_ms, speed_gain=speed_gain,
                  speed_feedback_filter=speed_feedback_filter, feedforward_gain=feedforward_gain,
                  acceleration_ms=acceleration_ms, samples=[])
    protected_reverse = (small_step and (pulses == SHORTER_STEP_PULSES or probe_step) and direction == -1
                         and before['pa'][23] == 6 and short_torque_profile)
    if hold_probe is not None and not (protected_reverse and short_filter_comparison and position_gain == 40
                                       and speed_gain == 300 and speed_integral_ms == 300):
        raise ValueError('HOLD probe requires the verified filtered reverse 192-pulse profile')
    if settle_hold_s and (not protected_reverse or hold_probe is not None or not .2 <= settle_hold_s <= 1.0):
        raise ValueError('Settled hold requires a bounded protected reverse step')
    guard_short_lag = index_target is not None or protected_reverse
    report['completion_requires_coin'] = protected_reverse
    ramp_samples = [] if short_filter_comparison else None
    if ramp_samples is not None:
        report['short_ramp_readback'] = ramp_samples
    expected_pr = before['pr'].copy()
    expected_pr[3] = step & 0xffff
    if index_target is not None:
        drive.indexed_step = step
    trigger_clear_verified = False
    try:
        drive.write(PR_STEP, step)
        check_cancel()
        report['enable_sent'] = True
        drive.write(53, 1)
        origin = before['monitor']['encoder_words'][0]
        for _ in range(5):
            check_cancel()
            sample = drive.monitor()
            require_still(sample)
            delta = (sample['encoder_words'][0] - origin + 32768) % 65536 - 32768
            if sample['mode'] != 0 or abs(delta) > 32:
                raise RuntimeError('Unexpected change before Pr trigger')
            if on_sample is not None:
                on_sample(sample, 'pr_enabling')
            time.sleep(.1)
        if not sample['outputs'] & 8:
            raise RuntimeError('Enabled output state was not observed')
        if (drive.read(0x200, 26) != expected_pr or drive.read(0x10f, 5) != [0] * 5
                or drive.read(0x11e, 2) != [0, 0]):
            raise RuntimeError('Pr displacement or selector baseline changed')
        if torque_limits is not None and {a: drive.read(a)[0] for a in torque_limits} != torque_limits:
            raise RuntimeError('Torque limit changed before trigger')
        if guard_short_lag and drive.read(23)[0] != speed_limit:
            raise RuntimeError('Speed limit changed before trigger')
        if drive.read(9)[0] != position_gain or drive.read(42)[0] != smoothing_ms:
            raise RuntimeError('Position loop gain or S curve changed before trigger')
        if (speed_integral_ms != 150 or compare_position_filter) and drive.read(6)[0] != speed_integral_ms:
            raise RuntimeError('Speed integral changed before trigger')
        if speed_gain != 300 and drive.read(5)[0] != speed_gain:
            raise RuntimeError('Speed gain changed before trigger')
        if speed_feedback_filter != BASE_SPEED_FEEDBACK_FILTER and drive.read(8)[0] != speed_feedback_filter:
            raise RuntimeError('Speed feedback filter changed before trigger')
        if feedforward_gain and drive.read(POSITION_FEEDFORWARD, 2) != [feedforward_gain, BASE_FEEDFORWARD_FILTER]:
            raise RuntimeError('Feedforward gain or filter changed before trigger')
        if acceleration_ms != BASE_ACCELERATION_MS and drive.read(40, 2) != [acceleration_ms, BASELINE[41]]:
            raise RuntimeError('Acceleration or deceleration changed before trigger')
        if compare_position_filter and (drive.read(POSITION_FILTER)[0] != position_filter_word
                                        or drive.read(POSITION_FILTER_TYPE)[0] != position_filter_type):
            raise RuntimeError('Position filter changed before trigger')
        if index_target is not None or expected_origin is not None:
            sample = drive.monitor()
            require_still(sample)
            if (sample['mode'] != 0 or not sample['outputs'] & 8 or
                    abs(encoder_count(sample) - encoder_count(before['monitor'])) > 32):
                raise RuntimeError('Indexed start moved before the trigger')
        check_cancel()

        previous = sample['encoder_words'][0]
        report['trigger_origin_count'] = encoder_count(sample)
        if expected_origin is not None and abs(report['trigger_origin_count'] - expected_origin) > INDEX_TOLERANCE:
            raise RuntimeError('Encoder left the requested start window before the trigger')
        command_origin = sample['raw'][3]
        total = 0
        zero_samples = 0
        settled_since = None
        settled_min = settled_max = 0
        report['trigger_sent'] = True
        start = time.monotonic()
        drive.write(PR_FORCE, 8)
        drive.write(PR_FORCE, 0)
        trigger_clear_verified = True
        previous_time = None
        capped_slow_since = None
        while time.monotonic() - start < 5:
            check_cancel()
            sample = drive.monitor()
            stamp = time.monotonic()
            count = sample['encoder_words'][0]
            delta = (count - previous + 32768) % 65536 - 32768
            total += delta
            elapsed = stamp - start
            command_delta = (sample['raw'][3] - command_origin + 32768) % 65536 - 32768
            # 0x1003 is the low word of the drive's accumulated position command.
            # A finite increment fits inside one signed low-word difference.
            command_ceiling = min(expected_counts + 512, (elapsed + .15) * pr_speed * 131072 / 60 + 512)
            estimate = None
            if previous_time is not None or small_step:
                gap = stamp - (start if previous_time is None else previous_time)
                max_gap = .45 if previous_time is None else .25
                if not .01 <= gap <= max_gap:
                    raise RuntimeError('Pr encoder sample interval outside bounds')
                estimate = delta / gap * 60 / 131072
            row = {**sample, 'elapsed_s': elapsed, 'encoder_delta': total,
                   'command_delta_counts': command_delta, 'encoder_estimated_motor_rpm': estimate}
            if hold_probe is not None:
                row['hold_phase'] = hold_probe.phase
            report['samples'].append(row)
            log.event('pr_finite_feedback', **row)
            if on_sample is not None:
                on_sample(row, 'pr_moving')
            if not -512 <= direction * command_delta <= command_ceiling:
                raise RuntimeError('Pr position command jumped ahead of the bounded speed trajectory')
            speed_peak = max(abs(sample['speed_rpm']), abs(estimate or 0))
            speed_exceeded = speed_peak >= speed_limit if small_step else speed_peak > speed_limit
            if (log.error or sample['alarm'] or sample['inputs'] or sample['mode'] != 0 or speed_exceeded
                    or not -reverse_margin <= direction * total <= expected_counts + forward_margin):
                raise RuntimeError('Pr speed, direction, displacement or feedback guard failed')
            if guard_short_lag:
                lag_stop = short_pr_lag_stop(report['samples'], direction, expected_counts)
                if forward_baseline_index and lag_stop is None and len(report['samples']) == 3:
                    recent = report['samples']
                    if (all(abs(item['encoder_delta']) <= 8 for item in recent)
                            and command_delta >= expected_counts / 2 and following_error(row) >= expected_counts / 2):
                        lag_stop = 'Pr command advanced while the encoder was nearly stationary'
                if lag_stop:
                    report['lag_stop'] = {'reason': lag_stop, 'elapsed_s': elapsed}
                    raise RuntimeError(lag_stop)
            if ramp_samples is not None and len(ramp_samples) < 2:
                # Frozen from the previous 192-pulse PA19=100 readback, not the target parameter.
                previous = ramp_samples[-1]['command_counts'] if ramp_samples else 0
                window = (.36, .46) if ramp_samples else (.27, .36)
                baseline = min(expected_counts, 1619 + (elapsed - .312) * 8200)
                counts = direction * command_delta
                if not (window[0] <= elapsed <= window[1] and previous < counts <= baseline - 250):
                    raise RuntimeError('Pr position command did not show the required slower ramp')
                ramp_samples.append({'elapsed_s': elapsed, 'command_counts': counts, 'baseline_counts': baseline})
            if small_step and before['pa'][23] == 6 and short_torque_profile:
                if not sample['outputs'] & 8:
                    raise RuntimeError('Pr enable output dropped during the step')
                torque = signed16(sample['raw'][7])
                torque_capped = torque <= signed16(torque_limits[35]) or torque >= torque_limits[34]
                capped_and_slow = (sample['speed_rpm'] == 0 and estimate is not None and abs(estimate) <= .25
                                   and torque_capped
                                   and abs(following_error(sample)) > tolerance)
                if capped_and_slow:
                    if capped_slow_since is None:
                        capped_slow_since = stamp
                    if stamp - capped_slow_since >= .5:
                        raise RuntimeError('Pr stalled near zero speed at the torque limit')
                else:
                    capped_slow_since = None
            if hold_probe is not None:
                check_cancel()
                if hold_probe.observe(drive, report['samples'], expected_counts):
                    report['status'] = 'pr_hold_observation_complete'
                    break
            if startup_compare and elapsed >= .95:
                report['diagnostic_end_s'] = elapsed
                report['status'] = 'pr_startup_observation_complete'
                break
            settled = abs(direction * total - expected_counts) <= tolerance and sample['speed_rpm'] == 0 and abs(delta) <= 32
            if protected_reverse:
                settled = (settled and direction * command_delta >= expected_counts
                           and bool(sample['outputs'] & COIN_OUTPUT))
            if settled and hold_probe is None:
                if settled_since is None:
                    settled_since = elapsed
                    settled_min = settled_max = total
                else:
                    settled_min, settled_max = min(settled_min, total), max(settled_max, total)
                    if settle_hold_s and settled_max - settled_min > 16:
                        settled_since = elapsed
                        settled_min = settled_max = total
                        zero_samples = 0
                zero_samples += 1
                if zero_samples >= 3 and elapsed - settled_since >= settle_hold_s:
                    if settle_hold_s:
                        report['settled_hold'] = {'elapsed_s': elapsed - settled_since,
                                                  'encoder_span_counts': settled_max - settled_min,
                                                  'samples': zero_samples}
                    report['status'] = 'finite_displacement_verified_in_motor_feedback'
                    break
            else:
                zero_samples = 0
                settled_since = None
            previous, previous_time = count, stamp
        else:
            raise RuntimeError('Pr did not reach and hold the requested encoder displacement within 5 seconds')
    except (Exception, KeyboardInterrupt) as exc:
        report['trial_error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        errors = []
        capture_stop = trace_stop and trigger_clear_verified and hold_probe is None
        for address in (53, PR_FORCE):
            if address == PR_FORCE and hold_probe is not None and errors:
                # An uncleared HOLD can be safer than releasing a still-enabled target.
                break
            try:
                if address == 53 and capture_stop:
                    disable_requested = time.monotonic()
                drive.write(address, 0)
            except Exception as exc:
                errors.append(str(exc))
                continue
            if address == 53 and capture_stop:
                feedback = {'request_elapsed_s': disable_requested - start,
                            'readback_s': time.monotonic() - disable_requested, 'samples': []}
                report['early_stop_feedback'] = feedback
                retry_disable = False
                try:
                    low, high, inputs, outputs = drive.read(0x100d, 4)
                    stamp = time.monotonic()
                    encoder_first = {
                        'encoder_words': [low, high], 'inputs': inputs, 'outputs': outputs,
                        'elapsed_s': stamp - start, 'seconds_after_disable_request': stamp - disable_requested,
                        'encoder_delta': signed16((low - report['trigger_origin_count']) & 0xffff),
                    }
                    retry_disable = bool(outputs & 8)
                    feedback['encoder_first'] = encoder_first
                    log.event('pr_early_stop_encoder', **encoder_first)
                except Exception as exc:
                    feedback['encoder_first_error'] = str(exc)
                try:
                    while not retry_disable and len(feedback['samples']) < 7:
                        stopped_sample = drive.monitor()
                        stamp = time.monotonic()
                        retry_disable = bool(stopped_sample['outputs'] & 8)
                        row = {**stopped_sample, 'elapsed_s': stamp - start,
                               'seconds_after_disable_request': stamp - disable_requested,
                               'encoder_delta': signed16((encoder_count(stopped_sample)
                                                          - report['trigger_origin_count']) & 0xffff)}
                        feedback['samples'].append(row)
                        log.event('pr_early_stop_feedback', **row)
                        if retry_disable:
                            break
                        if on_sample is not None:
                            on_sample(row, 'pr_stopping')
                except Exception as exc:
                    feedback['error'] = str(exc)
                if retry_disable:
                    feedback['disable_retried'] = True
                    try:
                        drive.write(53, 0)
                    except Exception as exc:
                        errors.append(str(exc))
        if not errors:
            try:
                cleanup = {}
                clear_faulted_target(drive, log, cleanup, indexed_step=step if index_target is not None else 0)
                report['after'] = cleanup['after']
                if report['after']['monitor']['alarm']:
                    report['status'] = 'stopped_with_drive_alarm'
                if on_sample is not None:
                    on_sample(report['after']['monitor'], 'pr_stopped')
            except Exception as exc:
                errors.append(str(exc))
        if index_target is not None:
            drive.indexed_step = 0
        if errors:
            report['status'] = 'stop_unverified'
            raise RuntimeError('Could not verify finite Pr stop and zero displacement restore: ' + ', '.join(errors))
        if report['after']['monitor']['alarm'] and 'trial_error' not in report:
            raise RuntimeError('Drive alarm appeared during stopping')
        if report.get('trigger_sent'):
            stopped = report['after']['monitor']
            stopped_delta = signed16((encoder_count(stopped) - report['trigger_origin_count']) & 0xffff)
            report['stopped_encoder_delta'] = stopped_delta
            last_enabled = next((row for row in reversed(report['samples']) if row['outputs'] & 8), None)
            if last_enabled is not None:
                report['disable_recoil_counts'] = signed16((encoder_count(stopped) - encoder_count(last_enabled)) & 0xffff)
            if small_step and report.get('status') == 'finite_displacement_verified_in_motor_feedback':
                if (abs(direction * stopped_delta - expected_counts) > tolerance or
                        (index_target is not None and abs(encoder_count(stopped) - index_target) > tolerance)):
                    report['status'] = 'stopped_outside_motor_target'
                    raise RuntimeError('Motor position left the target window after disabling')


def restore_torque_limits(drive, report):
    stopped = inspect(drive)
    report['comparison_stop'] = stopped
    gain = stopped['pa'][9]
    smoothing_ms = stopped['pa'][42]
    pr_speed = stopped['pr'][4]
    if (gain, smoothing_ms, pr_speed) not in ((40, 0, 4), (80, 0, 4), (80, 1000, 4), (80, 0, 2)):
        raise RuntimeError('Unrecognized position gain or S curve; no changes made')
    require_configuration(stopped, staged=True, position_gain=gain, smoothing_ms=smoothing_ms, pr_speed=pr_speed)
    current = {a: drive.read(a)[0] for a in ORIGINAL_TORQUE}
    if (current[34] not in (ORIGINAL_TORQUE[34], *TORQUE_CAPS)
            or current[35] not in (ORIGINAL_TORQUE[35], *((-cap) & 0xffff for cap in TORQUE_CAPS))):
        raise RuntimeError('Unrecognized torque limits; no changes made')
    if gain == 40 or smoothing_ms or pr_speed == 2:
        if current != {34: 14, 35: (-14) & 0xffff}:
            raise RuntimeError('Position tuning did not match its bounded comparison profile')
    if gain == 40:
        drive.write(9, 80)
    if smoothing_ms:
        drive.write(42, 0)
    if pr_speed == 2:
        drive.write(PR_SPEED, 4)
    report['restored_position_gain'] = drive.read(9)[0]
    report['restored_smoothing_ms'] = drive.read(42)[0]
    if report['restored_position_gain'] != 80 or report['restored_smoothing_ms'] != 0:
        raise RuntimeError('Original position gain or S curve did not read back')
    for address, value in ORIGINAL_TORQUE.items():
        if current[address] != value:
            drive.write(address, value)
    report['torque_restore_words'] = {a: drive.read(a)[0] for a in ORIGINAL_TORQUE}
    if report['torque_restore_words'] != ORIGINAL_TORQUE:
        raise RuntimeError('Original torque limits did not read back')


def check_two_rpm_step(drive, log, report):
    require_configuration(inspect(drive), staged=True)
    capped = {34: 14, 35: (-14) & 0xffff}
    if {a: drive.read(a)[0] for a in capped} != capped:
        raise RuntimeError('The 2 RPM comparison requires the already verified 14 percent torque limits')
    report['torque_limit_words'] = capped
    try:
        drive.write(PR_SPEED, 2)
        check_finite_step(drive, log, report, 1, torque_limits=capped, pr_speed=2)
    finally:
        stopped = inspect(drive)
        report['comparison_stop'] = stopped
        pr_speed = stopped['pr'][4]
        if pr_speed not in (2, 4):
            raise RuntimeError('Unknown Pr speed during comparison cleanup')
        # Restoring the higher profile speed requires an alarm-free stop.
        require_configuration(stopped, staged=True, pr_speed=pr_speed)
        if pr_speed == 2:
            drive.write(PR_SPEED, 4)
        report['restored_pr_speed_rpm'] = drive.read(PR_SPEED)[0]


def check_capped_step(drive, log, report, direction, cap, position_gain=80, smoothing_ms=0):
    if cap not in TORQUE_CAPS:
        raise ValueError('Unapproved diagnostic torque cap')
    if ((position_gain, smoothing_ms) not in ((40, 0), (80, 0), (80, 1000))
            or ((position_gain, smoothing_ms) != (80, 0) and cap != 14)):
        raise ValueError('Position tuning is restricted to the bounded 14 percent comparisons')
    capped = {34: cap, 35: (-cap) & 0xffff}
    require_configuration(inspect(drive), staged=True)
    if {a: drive.read(a)[0] for a in ORIGINAL_TORQUE} != ORIGINAL_TORQUE:
        raise RuntimeError('Unexpected original torque limits')
    report['torque_limit_words'] = capped
    report['position_gain'] = position_gain
    report['smoothing_ms'] = smoothing_ms
    try:
        for address, value in capped.items():
            drive.write(address, value)
        if position_gain != 80:
            drive.write(9, position_gain)
        if smoothing_ms:
            drive.write(42, smoothing_ms)
        check_finite_step(drive, log, report, direction, torque_limits=capped,
                          position_gain=position_gain, smoothing_ms=smoothing_ms)
    finally:
        try:
            restore_torque_limits(drive, report)
        except Exception as exc:
            report['status'] = 'torque_restore_unverified'
            report['torque_restore_error'] = str(exc)
            raise


def clear_faulted_target(drive, log, report, indexed_step=0):
    before = inspect(drive)
    report['before'] = before
    step_word = before['pr'][3]
    gain = before['pa'][9]
    smoothing_ms = before['pa'][42]
    pr_speed = before['pr'][4]
    integral = before['pa'][6]
    speed_gain = before['pa'][5]
    speed_feedback_filter = before['pa'][8]
    acceleration_ms = before['pa'][40]
    profile = (gain, smoothing_ms, pr_speed)
    known_standard = integral == 150 and profile in ((40, 0, 4), (80, 0, 4), (80, 1000, 4), (80, 0, 2))
    known_slow_reverse = (integral == 150 and profile == (40, 0, 3) and before['pa'][23] == 6
                          and speed_gain == 300 and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff))
    known_probe = (step_word == PROBE_STEP_WORD and integral == 150 and profile == (40, 0, 4)
                   and before['pa'][23] == 6 and speed_gain == 300)
    known_short = integral == 300 and (profile == (40, 0, 4) and step_word in SHORT_STEP_WORDS
                                      or profile == (40, 0, 3) and step_word in (0, WIDE_STEP_PULSES,
                                                                               (-WIDE_STEP_PULSES) & 0xffff))
    known_filtered = (integral == 300 and profile == (LOW_FILTERED_POSITION_GAIN, 0, 4)
                      and step_word in (0, SMALL_STEP_PULSES, (-SMALL_STEP_PULSES) & 0xffff))
    known_low_gain_hold = (integral == 150 and profile == (LOW_FILTERED_POSITION_GAIN, 0, 4)
                           and before['pa'][23] == 6 and speed_gain == 300
                           and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff))
    known_higher_gain = (integral == 300 and profile == (HIGHER_SHORT_POSITION_GAIN, 0, 4)
                         and before['pa'][23] == 6 and speed_gain == 300
                         and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff))
    known_intermediate_integral = (integral == INTERMEDIATE_SHORT_INTEGRAL and profile == (40, 0, 4)
                                   and before['pa'][23] == 6 and speed_gain == 300
                                   and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff))
    slow_steps = (0, WIDE_STEP_PULSES, (-WIDE_STEP_PULSES) & 0xffff)
    if before['pa'][23] == 6:
        slow_steps += (SHORTER_STEP_PULSES, (-SHORTER_STEP_PULSES) & 0xffff)
    known_slow_integral = integral == 450 and profile == (40, 0, 4) and step_word in slow_steps
    known_index = (abs(indexed_step) in INDEX_PULSES and step_word == (indexed_step & 0xffff)
                   and integral == 300 and profile == (40, 0, 4) and before['pa'][23] == 6 and speed_gain == 300)
    if (before['monitor']['mode'] != 0 or not (known_standard or known_short or known_slow_integral or known_slow_reverse
                                             or known_filtered or known_higher_gain or known_index
                                             or known_intermediate_integral or known_low_gain_hold)
            or (not (known_index or known_probe)
                and step_word not in SHORT_STEP_WORDS | {STEP_PULSES, (-STEP_PULSES) & 0xffff})):
        raise RuntimeError('Not the known finite Pr configuration')
    if speed_gain != 300:
        low_gain_step = speed_gain == LOW_FILTERED_SPEED_GAIN and step_word in (
            0, SMALL_STEP_PULSES, (-SMALL_STEP_PULSES) & 0xffff)
        high_gain_step = (speed_gain == HIGHER_SHORT_SPEED_GAIN and before['pa'][23] == 6
                          and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff))
        if integral != 300 or profile != (40, 0, 4) or not (low_gain_step or high_gain_step):
            raise RuntimeError('Not the known speed-gain comparison profile')
    if speed_feedback_filter != BASE_SPEED_FEEDBACK_FILTER and not (
            speed_feedback_filter == TEST_SPEED_FEEDBACK_FILTER and integral == 150 and profile == (40, 0, 4)
            and before['pa'][23] == 6 and speed_gain == 300 and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff)):
        raise RuntimeError('Not the known speed feedback filter comparison profile')
    if acceleration_ms != BASE_ACCELERATION_MS and not (
            acceleration_ms == TEST_ACCELERATION_MS and integral == 150 and profile == (40, 0, 4)
            and before['pa'][23] == 6 and speed_gain == 300 and speed_feedback_filter == BASE_SPEED_FEEDBACK_FILTER
            and step_word in (0, (-SHORTER_STEP_PULSES) & 0xffff)):
        raise RuntimeError('Not the known acceleration comparison profile')
    require_configuration(before, staged=True, allow_alarm=True, step_word=step_word,
                          position_gain=gain, smoothing_ms=smoothing_ms, pr_speed=pr_speed,
                          speed_integral_ms=integral, speed_gain=speed_gain, speed_feedback_filter=speed_feedback_filter,
                          acceleration_ms=acceleration_ms)
    origin = before['monitor']['encoder_words'][0]
    for _ in range(3):
        sample = drive.monitor()
        log.event('pr_before_faulted_target_clear', **sample)
        require_still({**sample, 'alarm': 0})
        delta = (sample['encoder_words'][0] - origin + 32768) % 65536 - 32768
        if sample['mode'] != 0 or sample['outputs'] & 8 or abs(delta) > 8:
            raise RuntimeError('Stationary disabled state was not sustained')
        time.sleep(.1)
    if step_word:
        drive.write(PR_STEP, 0)
    report['after'] = inspect(drive)
    require_configuration(report['after'], staged=True, allow_alarm=True, position_gain=gain,
                          smoothing_ms=smoothing_ms, pr_speed=pr_speed, speed_integral_ms=integral, speed_gain=speed_gain,
                          speed_feedback_filter=speed_feedback_filter, acceleration_ms=acceleration_ms)
    report['status'] = 'faulted_target_zero_and_disabled_verified'


def main():
    import serial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM3')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--stage', action='store_true')
    action.add_argument('--restore', action='store_true')
    action.add_argument('--check-zero-trigger', action='store_true')
    action.add_argument('--soft-restart', action='store_true')
    action.add_argument('--soft-restart-speed', action='store_true')
    action.add_argument('--check-finite-step', choices=('forward', 'reverse'))
    action.add_argument('--clear-faulted-target', action='store_true')
    action.add_argument('--clear-overspeed', action='store_true', help='Clear Err1 once after verifying disabled stop')
    action.add_argument('--restore-torque-limits', '--restore-comparison', action='store_true',
                        help='Restore known comparison gain and limits after verified alarm-free stop')
    parser.add_argument('--torque-limit-percent', type=int, choices=TORQUE_CAPS, help='Temporary symmetric internal torque cap')
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument('--position-gain-40', action='store_true', help='Compare lower PA9 with the 14 percent torque cap')
    tuning.add_argument('--pr-s-curve-1000', action='store_true', help='Compare PA42=1000 ms with the 14 percent torque cap')
    args = parser.parse_args()
    if args.torque_limit_percent and not args.check_finite_step:
        parser.error('--torque-limit-percent requires --check-finite-step')
    if (args.position_gain_40 or args.pr_s_curve_1000) and args.torque_limit_percent != 14:
        parser.error('Pr tuning comparisons require --torque-limit-percent 14')
    folder = ROOT / 'results' / 'turntable_stability'
    folder.mkdir(parents=True, exist_ok=True)
    key = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8] + '_pr_stage'
    report = {'port': args.port, 'status': 'failed', 'enable_sent': False, 'trigger_sent': False}
    log = Journal(folder / (key + '.jsonl'))
    try:
        if (args.stage or args.restore or args.check_zero_trigger or args.soft_restart or args.soft_restart_speed
                or args.check_finite_step
                or args.restore_torque_limits or args.clear_overspeed):
            report['commissioning_records'] = commissioning_records(require_mount=bool(args.check_finite_step))
        with serial.Serial(args.port, 9600, bytesize=8, parity='N', stopbits=2,
                           timeout=.01, write_timeout=.3) as port:
            if args.stage or args.restore:
                apply_profile(StageDrive(port, log), log, report, restoring=args.restore)
            elif args.check_zero_trigger:
                check_zero_trigger(ZeroPrDrive(port, log), log, report)
            elif args.soft_restart or args.soft_restart_speed:
                soft_restart(RtuDrive(port, log), log, report, target_mode=int(args.soft_restart_speed))
            elif args.check_finite_step:
                drive = FinitePrDrive(port, log)
                direction = 1 if args.check_finite_step == 'forward' else -1
                try:
                    if args.torque_limit_percent:
                        check_capped_step(drive, log, report, direction, args.torque_limit_percent,
                                          position_gain=40 if args.position_gain_40 else 80,
                                          smoothing_ms=1000 if args.pr_s_curve_1000 else 0)
                    else:
                        check_finite_step(drive, log, report, direction)
                finally:
                    if report.get('after', {}).get('monitor', {}).get('alarm') == 1:
                        record_overspeed_recovery(drive, log, report)
            elif args.clear_faulted_target:
                clear_faulted_target(FinitePrDrive(port, log), log, report)
            elif args.clear_overspeed:
                clear_overspeed(RtuDrive(port, log), log, report)
            elif args.restore_torque_limits:
                restore_torque_limits(FinitePrDrive(port, log), report)
                report['status'] = 'torque_limits_restored'
            else:
                report.update(status='inspection_complete', snapshot=inspect(ReadOnlyDrive(port, log)))
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        log.close()
        path = folder / (key + '.json')
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    state = report.get('after', report.get('snapshot', {})).get('monitor', {})
    print(json.dumps({'status': report['status'], 'error': report.get('error'), 'mode': state.get('mode'),
                      'report': str(path)}))
    return int(report['status'] not in ('inspection_complete', 'zero_displacement_profile_staged',
                                        'configuration_restored', 'zero_trigger_readback_verified',
                                        'position_mode_verified_after_soft_restart',
                                        'speed_mode_verified_after_soft_restart',
                                        'finite_displacement_verified_in_motor_feedback',
                                        'faulted_target_zero_and_disabled_verified', 'torque_limits_restored',
                                        'no_alarm_to_clear', 'alarm_already_cleared', 'overspeed_alarm_cleared_disabled'))


if __name__ == '__main__':
    raise SystemExit(main())
