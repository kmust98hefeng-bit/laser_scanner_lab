"""Bounded start checks in internal-speed mode."""
import time

from p100s_internal_speed import InternalDrive, check_sustained_lag, encoder_phase_delta, encoder_rate, stop
from p100s_jog import require_still, signed16
from p100s_pr_stage import encoder_count
from p100s_speed_tuning import TuningDrive


REFERENCE_RPM = 2
MAX_DURATION_S = 2.8
MAX_FEEDBACK_GAP_S = .26
STOP_COUNTS = 2516
MAX_SETTLED_COUNTS = 3800
MAX_IDLE_SPREAD_COUNTS = 8


class ReducedLoadDrive(InternalDrive):
    reference_rpm = REFERENCE_RPM
    direction = 1

    def write(self, address, value):
        if (address, value) not in (
                (53, 0), (53, 1), (24, 0), (24, self.direction * self.reference_rpm), (0x111, 0)):
            raise ValueError('Outside the bounded start qualification')
        return super().write(address, value)


class LoadedStartDrive(ReducedLoadDrive):
    reference_rpm = 4


class LoadedReverseStartDrive(LoadedStartDrive):
    direction = -1


class LoadedForwardTorqueComparisonDrive(LoadedStartDrive):
    forward_torque_limits = (14, 15, 16)

    def set_forward_torque_limit(self, percent):
        if percent not in self.forward_torque_limits:
            raise ValueError('Forward torque comparison requires 14, 15 or 16 percent')
        if self.read(35) != [65522]:
            raise RuntimeError('Reverse torque limit changed')
        return InternalDrive.write(self, 34, percent)


class LoadedThreeRpmDrive(LoadedStartDrive):
    reference_rpm = 3


class LoadedIndexDrive(LoadedThreeRpmDrive):
    def __init__(self, port, log, direction):
        if direction not in (-1, 1):
            raise ValueError('Index direction must be -1 or 1')
        super().__init__(port, log)
        self.direction = direction

    def write(self, address, value):
        if address == 24 and value:
            if value != self.direction * self.reference_rpm:
                raise ValueError('Only the selected signed 3 rpm indexing reference is allowed')
            return InternalDrive.write(self, address, value)
        return super().write(address, value)


class LoadedSmoothedStartDrive(LoadedStartDrive):
    def set_s_curve(self, milliseconds):
        if milliseconds not in (0, 500) or self.read(53)[0] or self.read(24)[0]:
            raise ValueError('S-curve comparison requires a disabled drive and zero reference')
        sample = self.monitor()
        require_still(sample)
        if sample['mode'] != 1 or sample['outputs'] != 18:
            raise RuntimeError('S-curve comparison requires disabled speed mode')
        return InternalDrive.write(self, 42, milliseconds)


class LoadedLowerGainStartDrive(LoadedStartDrive):
    def set_speed_gain(self, gain):
        if gain not in (150, 300):
            raise ValueError('Unsupported proportional gain for the loaded comparison')
        sample = self.monitor()
        require_still(sample)
        if sample['mode'] != 1 or sample['outputs'] != 18:
            raise RuntimeError('Gain comparison requires disabled speed mode')
        return TuningDrive.write(self, 5, gain)


class LoadedEarlyDrive(LoadedStartDrive):
    def set_integral(self, milliseconds):
        if milliseconds not in (150, 300):
            raise ValueError('Unsupported early speed-loop comparison value')
        return InternalDrive.write(self, 6, milliseconds)


class LoadedZeroDrive(LoadedEarlyDrive):
    def write(self, address, value):
        if (address, value) not in ((53, 0), (53, 1), (24, 0), (0x111, 0)):
            raise ValueError('Only zero-reference enable and cleanup are allowed')
        return super().write(address, value)


def qualify(drive, log, report, preflight, camera, expected_origin):
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=False)


def qualify_loaded_start(drive, log, report, preflight, camera, expected_origin):
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True, zero_stability=True)


def qualify_loaded_reverse_start(drive, log, report, preflight, camera, expected_origin):
    if not isinstance(drive, LoadedReverseStartDrive):
        raise ValueError('Reverse start qualification requires the bounded reverse drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True,
                    zero_stability=True, direction=-1)


def qualify_loaded_slow_integral_start(drive, log, report, preflight, camera, expected_origin, matched_origin):
    """Use the standard loaded start window with only PA6 set to 300 ms."""
    if not isinstance(drive, LoadedEarlyDrive) or isinstance(drive, LoadedZeroDrive):
        raise ValueError('Slow integral comparison requires the bounded speed drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, zero_stability=True, matched_origin=matched_origin, integral_ms=300)


def qualify_loaded_forward_torque_15(drive, log, report, preflight, camera, expected_origin, matched_origin):
    return qualify_loaded_forward_torque(drive, log, report, preflight, camera, expected_origin, matched_origin, 15)


def qualify_loaded_forward_torque(drive, log, report, preflight, camera, expected_origin, matched_origin, percent):
    if not isinstance(drive, LoadedForwardTorqueComparisonDrive) or percent not in (15, 16):
        raise ValueError('Forward torque comparison requires the bounded drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, zero_stability=True, forward_torque_limit=percent, matched_origin=matched_origin)


def qualify_loaded_three_rpm(drive, log, report, preflight, camera, expected_origin):
    if not isinstance(drive, LoadedThreeRpmDrive):
        raise ValueError('Three-rpm comparison requires the bounded three-rpm drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, loaded_reference_rpm=3, zero_stability=True)


def qualify_loaded_index(drive, log, report, preflight, camera, expected_origin, stop_at_counts, *, fine=False,
                         observe_zero_cut=False, fine_duration_s=.64):
    minimum, maximum = (16, 256) if fine else (128, 1250)
    if (not isinstance(drive, LoadedIndexDrive) or not minimum <= stop_at_counts <= maximum
            or (observe_zero_cut and not fine)
            or (fine_duration_s != .64 and (fine_duration_s != .90 or not observe_zero_cut))):
        raise ValueError('Index step requires the bounded signed drive and displacement')
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True,
                    loaded_reference_rpm=3, zero_stability=True, direction=drive.direction,
                    index_stop_counts=stop_at_counts, index_fine=fine, observe_zero_cut=observe_zero_cut,
                    index_fine_duration_s=fine_duration_s)


def observe_index_zero_cut(drive, log, report, camera, origin, previous):
    """Observe a normal fine-step cut while enabled, then release and sample promptly."""
    cut = {'request_monotonic_ns': time.monotonic_ns(), 'enabled_samples': []}
    report['zero_cut'] = cut
    drive.write(24, 0)
    cut['verified_monotonic_ns'] = time.monotonic_ns()
    for _ in range(3):
        camera.check()
        sample = {**drive.monitor(), 'sample_monotonic_ns': time.monotonic_ns()}
        gap = (sample['sample_monotonic_ns'] - previous['sample_monotonic_ns']) / 1e9
        rate = encoder_rate(previous['encoder_words'], sample['encoder_words'], gap)
        phase = encoder_count(sample)
        cut['enabled_samples'].append({**sample, 'encoder_phase': phase, 'interval_rpm': rate})
        if (sample['alarm'] or sample['inputs'] or sample['outputs'] != 26 or sample['mode'] != 1
                or sample['speed_command_raw'] or log.error or gap > MAX_FEEDBACK_GAP_S
                or abs(rate) >= 6 or abs(sample['speed_rpm']) >= 6 or abs(signed16(sample['raw'][7])) > 14
                or not -32 <= drive.direction * encoder_phase_delta(origin, phase) <= 256
                or abs(encoder_phase_delta(encoder_count(previous), phase)) > 64
                or sample['sample_monotonic_ns'] - cut['request_monotonic_ns'] > 450_000_000):
            raise RuntimeError('Enabled zero-cut guard stopped the trial')
        previous = sample
    cut['release_request_monotonic_ns'] = time.monotonic_ns()
    drive.write(53, 0)
    cut['release_verified_monotonic_ns'] = time.monotonic_ns()
    low, high, inputs, outputs = drive.read(0x100d, 4)
    cut['first_disabled'] = {'encoder_phase': low | high << 16, 'inputs': inputs, 'outputs': outputs,
                             'sample_monotonic_ns': time.monotonic_ns()}
    if inputs or outputs != 18:
        raise RuntimeError('Quick read did not confirm the expected disabled state')


def qualify_loaded_smoothed_start(drive, log, report, preflight, camera, expected_origin):
    if not isinstance(drive, LoadedSmoothedStartDrive):
        raise ValueError('S-curve comparison requires the bounded smoothed-start drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True, s_curve_ms=500)


def qualify_loaded_lower_gain(drive, log, report, preflight, camera, expected_origin):
    if not isinstance(drive, LoadedLowerGainStartDrive):
        raise ValueError('Gain comparison requires the bounded lower-gain drive')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, speed_gain=150, zero_stability=True)


def qualify_loaded_early(drive, log, report, preflight, camera, expected_origin, integral_ms):
    if integral_ms not in (150, 300):
        raise ValueError('Unsupported early speed-loop comparison value')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, early_integral_ms=integral_ms)


def qualify_loaded_zero(drive, log, report, preflight, camera, expected_origin, integral_ms, *,
                        enabled_samples=3, speed_gain=300):
    if (not isinstance(drive, LoadedZeroDrive) or integral_ms not in (150, 300)
            or enabled_samples not in (1, 3) or speed_gain not in (150, 300)):
        raise ValueError('Zero-only comparison requires the bounded drive and supported settings')
    return _qualify(drive, log, report, preflight, camera, expected_origin,
                    loaded=True, early_integral_ms=integral_ms, zero_only=True,
                    enabled_samples=enabled_samples, speed_gain=speed_gain)


def observe_loaded_zero_torque(drive, log, report, preflight, camera, expected_origin):
    """Observe the recurring -1% indication for three zero-only samples."""
    if not isinstance(drive, LoadedZeroDrive):
        raise ValueError('Torque diagnostic requires the zero-only write allowlist')
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True,
                    early_integral_ms=150, zero_only=True, zero_torque_diagnostic=True)


def qualify_loaded_pa5_zero(drive, log, report, preflight, camera, expected_origin, speed_gain):
    if not isinstance(drive, LoadedZeroDrive) or speed_gain not in (300, 150):
        raise ValueError('PA5 zero preflight requires the zero-only write allowlist and a supported gain')
    return _qualify(drive, log, report, preflight, camera, expected_origin, loaded=True, zero_only=True,
                    speed_gain=speed_gain, zero_stability=True)


def wait_for_zero_stability(drive, log, report, camera, origin):
    requested = report['enable_request_monotonic_ns']
    previous = requested
    quiet = []
    while time.monotonic_ns() - requested < 800_000_000:
        camera.check()
        sample = {**drive.monitor(), 'sample_monotonic_ns': time.monotonic_ns()}
        now = sample['sample_monotonic_ns']
        offset = encoder_phase_delta(origin, encoder_count(sample))
        sample['encoder_delta_counts'] = offset
        report['zero_samples'].append(sample)
        require_still(sample)
        torque = signed16(sample['raw'][7])
        if (sample['outputs'] != 26 or sample['mode'] != 1 or sample['speed_command_raw'] or log.error
                or abs(offset) > 8 or torque not in (-1, 0) or now - previous > MAX_FEEDBACK_GAP_S * 1e9):
            raise RuntimeError('Zero stability guard stopped the preflight')
        previous = now
        if now - requested >= 800_000_000:
            break
        if torque:
            quiet.clear()
            continue
        quiet.append(sample)
        if len(quiet) < 3:
            continue
        first = quiet[-3]['sample_monotonic_ns']
        offsets = [row['encoder_delta_counts'] for row in quiet[-3:]]
        if now - first < 150_000_000 or max(offsets) - min(offsets) > 2:
            continue
        optics = camera.stationary_between(first, now)
        if optics is not None and time.monotonic_ns() - requested < 800_000_000:
            report['zero_stability'] = {'interval_monotonic_ns': [first, now], 'encoder_offsets_counts': offsets,
                                        'optical': optics}
            return sample
    raise RuntimeError('Zero stability window expired before motor and optical confirmation')


def _qualify(drive, log, report, preflight, camera, expected_origin, *, loaded, early_integral_ms=None,
             zero_only=False, enabled_samples=3, loaded_reference_rpm=4, s_curve_ms=0, speed_gain=300,
             zero_torque_diagnostic=False, zero_stability=False, direction=1, index_stop_counts=None, index_fine=False,
             observe_zero_cut=False, index_fine_duration_s=.64, forward_torque_limit=14, matched_origin=None,
             integral_ms=150):
    """Use existing speed mode. Preflight must not wait for user or external I/O."""
    reference_rpm, speed_guard = (loaded_reference_rpm, 6) if loaded else (REFERENCE_RPM, 4)
    stop_counts, hard_counts = (8000, 10000) if loaded else (STOP_COUNTS, MAX_SETTLED_COUNTS)
    capped_rate_floor, capped_hold_s = (1, .35) if loaded else (.15, .5)
    duration_s = MAX_DURATION_S
    if early_integral_ms is not None:
        duration_s, stop_counts, hard_counts = .52, 64, 256
    if index_stop_counts is not None:
        duration_s, hard_counts = (index_fine_duration_s, 256) if index_fine else (1.4, 2500)
        stop_counts = min(index_stop_counts, hard_counts)
        report['index_step'] = {'reference_rpm': direction * reference_rpm, 'stop_at_counts': stop_counts,
                                'maximum_counts': hard_counts, 'time_limit_s': duration_s}
    if drive.reference_rpm != reference_rpm or drive.direction != direction:
        raise ValueError('Drive write bounds do not match the requested start check')
    preflight()
    camera.check()
    expected = {2: 8028, 4: 1, 5: speed_gain, 6: early_integral_ms or integral_ms, 7: 100, 8: 100, 22: 1, 23: 6,
                24: 0, 34: forward_torque_limit, 35: 65522, 42: s_curve_ms, 53: 0, 54: 0, 62: 4, 95: 17}
    readback = {a: drive.read(a)[0] for a in expected} if drive.read(71, 3) == [1, 96, 0] else {}
    report['parameter_readback'] = readback
    if (readback != expected or
            drive.read(0x100, 6) != [1, 2, 3, 4, 0, 0] or
            drive.read(0x10f, 5) != [0]*5 or drive.read(0x11e, 2) != [0, 0]):
        raise RuntimeError('Unexpected speed mode or guard configuration')
    if zero_only or zero_stability:
        baseline = []
        report['disabled_baseline'] = baseline
        for _ in range(5):
            camera.check()
            sample = {**drive.monitor(), 'sample_monotonic_ns': time.monotonic_ns()}
            baseline.append(sample)
            require_still(sample)
            allowed_torque = (-1, 0) if zero_torque_diagnostic else (0,)
            if (sample['outputs'] != 18 or sample['mode'] != 1 or sample['speed_command_raw']
                    or signed16(sample['raw'][7]) not in allowed_torque):
                raise RuntimeError('Zero-only disabled baseline did not match')
        offsets = [encoder_phase_delta(expected_origin, encoder_count(sample)) for sample in baseline]
        report['disabled_baseline_offset_counts'] = offsets
        if max(offsets) - min(offsets) > 4 or abs(sorted(offsets)[2]) > 4 or abs(offsets[-1]) > 8:
            raise RuntimeError('Disabled encoder baseline did not match the zero-only comparison origin')
        before = baseline[-1]
    else:
        before = drive.monitor()
    report['before'] = before
    require_still(before)
    origin = encoder_count(before)
    if (before['mode'] != 1 or before['outputs'] != 18 or before['speed_command_raw']
            or abs(encoder_phase_delta(expected_origin, origin)) > 16):
        raise RuntimeError('Current drive state did not match the measured stopped origin')
    if matched_origin is not None and abs(encoder_phase_delta(matched_origin, origin)) > 16:
        raise RuntimeError('Current phase is outside the matched origin window')
    preflight()
    camera.check()
    if zero_stability:
        camera.arm_stationary()
    report.update(status='enable_attempted', origin=origin, samples=[], zero_samples=[])
    try:
        report['enable_request_monotonic_ns'] = time.monotonic_ns()
        previous_sample_ns = report['enable_request_monotonic_ns']
        drive.write(53, 1)
        report['enable_readback_monotonic_ns'] = time.monotonic_ns()
        if zero_stability:
            sample = wait_for_zero_stability(drive, log, report, camera, origin)
        for _ in range(0 if zero_stability else enabled_samples):
            camera.check()
            sample = {**drive.monitor(), 'sample_monotonic_ns': time.monotonic_ns()}
            sample['encoder_delta_counts'] = encoder_phase_delta(origin, encoder_count(sample))
            report['zero_samples'].append(sample)
            require_still(sample)
            allowed_torque = (-1, 0) if zero_torque_diagnostic else (0,)
            if (sample['outputs'] != 26 or sample['mode'] != 1 or sample['speed_command_raw']
                    or abs(sample['encoder_delta_counts']) > 8
                    or signed16(sample['raw'][7]) not in allowed_torque):
                raise RuntimeError('Zero-reference enable was not stationary')
            if zero_torque_diagnostic:
                now_ns = sample['sample_monotonic_ns']
                if (now_ns - previous_sample_ns > MAX_FEEDBACK_GAP_S * 1e9
                        or now_ns - report['enable_request_monotonic_ns'] > 450_000_000):
                    raise RuntimeError('Zero-torque diagnostic timing window exceeded')
                previous_sample_ns = now_ns
        if zero_only:
            report['status'] = ('zero_torque_diagnostic_observed' if zero_torque_diagnostic
                                else 'zero_reference_observed')
            return
        if matched_origin is not None and abs(encoder_phase_delta(matched_origin, encoder_count(sample))) > 16:
            raise RuntimeError('Phase left the matched origin window during zero preflight')
        preflight()
        camera.check()
        started = previous_time = time.monotonic()
        previous = sample
        report['start_monotonic_ns'] = time.monotonic_ns()
        report['motion_attempted'] = True
        report['signed_reference_rpm'] = direction * reference_rpm
        drive.write(24, report['signed_reference_rpm'])
        stalled_since = lag_window = tracking_since = None
        report['longest_tracking_s'] = 0.0
        while time.monotonic() - started < duration_s:
            camera.check()
            sample = drive.monitor()
            now = time.monotonic()
            elapsed = now - started
            delta = encoder_phase_delta(origin, encoder_count(sample))
            gap = now - previous_time
            rate = encoder_rate(previous['encoder_words'], sample['encoder_words'], gap)
            torque = signed16(sample['raw'][7])
            row = {**sample, 'elapsed_s': elapsed, 'delta_counts': delta, 'estimated_rpm': rate,
                   'torque_pct': torque, 'sample_monotonic_ns': time.monotonic_ns()}
            report['samples'].append(row)
            log.event('bounded_speed_start_feedback', **row)
            previous, previous_time = row, now
            progress, forward_rate = direction * delta, direction * rate
            if (gap > MAX_FEEDBACK_GAP_S or sample['alarm'] or sample['mode'] != 1
                    or sample['inputs'] or sample['outputs'] != 26
                    or log.error or not -1 <= forward_rate < speed_guard
                    or not -1 <= direction * sample['speed_rpm'] < speed_guard
                    or not -14 <= torque <= forward_torque_limit or not -32 <= progress <= hard_counts):
                raise RuntimeError('Speed, torque, displacement, or feedback guard stopped the trial')
            if abs(forward_rate - reference_rpm) <= 1 and abs(direction * sample['speed_rpm'] - reference_rpm) <= 1:
                tracking_since = now if tracking_since is None else tracking_since
                report['longest_tracking_s'] = max(report['longest_tracking_s'], now - tracking_since)
            else:
                tracking_since = None
            if loaded:
                lag_window = check_sustained_lag(lag_window, now, progress, forward_rate, f'{reference_rpm} rpm')
            if loaded and index_stop_counts is None and report['longest_tracking_s'] >= .6:
                report['end_reason'] = 'motor_tracking_window_complete'
                report['tracking_interval_monotonic_ns'] = [round(tracking_since * 1e9), row['sample_monotonic_ns']]
                break
            if progress >= stop_counts:
                report['end_reason'] = 'encoder_displacement_gate'
                break
            if elapsed >= 1.4 and progress < 32:
                raise RuntimeError('Encoder did not make progress in the startup window')
            torque_cap = forward_torque_limit if direction == 1 else 14
            if direction * torque == torque_cap and abs(rate) < capped_rate_floor:
                stalled_since = now if stalled_since is None else stalled_since
                if now - stalled_since >= capped_hold_s:
                    raise RuntimeError('Torque reached its limit without sustained progress')
            else:
                stalled_since = None
        report.setdefault('end_reason', 'time_window')
        if observe_zero_cut:
            observe_index_zero_cut(drive, log, report, camera, origin, previous)
        report['status'] = 'bounded_observation_complete'
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='protected_stop', error=str(exc))
    finally:
        report['disable_request_monotonic_ns'] = time.monotonic_ns()
        try:
            def timestamp_stop(sample, _):
                sample['sample_monotonic_ns'] = time.monotonic_ns()

            report['stop'] = stop(drive, log, on_sample=timestamp_stop) if zero_torque_diagnostic else stop(drive, log)
            stopped = report['stop']['samples']
            deltas = [encoder_phase_delta(origin, encoder_count(sample)) for sample in stopped]
            report['stop_encoder_deltas'] = deltas
            if any(sample['outputs'] != 18 or sample['mode'] != 1 or sample['speed_command_raw']
                   or sample['inputs'] or sample['alarm'] or sample['speed_rpm'] for sample in stopped):
                raise RuntimeError('Disabled speed-mode readback did not match')
            if max(deltas) - min(deltas) > MAX_IDLE_SPREAD_COUNTS:
                raise RuntimeError('Encoder did not settle across the disabled samples')
        except Exception:
            report['status'] = 'stop_unverified_use_physical_emergency_stop'
            raise
        report['settled_net_counts'] = deltas[-1]
        report['stop_verified_monotonic_ns'] = time.monotonic_ns()
        lower, upper = (-8, 8) if zero_torque_diagnostic or (zero_only and zero_stability) else (-32, hard_counts)
        report['settled_in_bound'] = all(lower <= direction * delta <= upper for delta in deltas)
        if not report['settled_in_bound']:
            report['status'] = 'protected_stop'
            report['error'] = 'Disabled displacement exceeded the trial bound'
        camera.mark_post_stop()
        if zero_only and zero_stability and report['status'] == 'zero_reference_observed':
            try:
                report['post_disable_optical'] = camera.stationary_between(
                    report['stop_verified_monotonic_ns'], time.monotonic_ns())
                if report['post_disable_optical'] is None:
                    raise RuntimeError('Missing stopped optical coverage after disable')
            except Exception as exc:
                report.update(status='protected_stop', error=str(exc))
