"""Bounded coupled 2/3/4 motor-RPM comparison with feedback-gated steps."""
import time

from p100s_alarm_recovery import record_overspeed_recovery
from p100s_internal_speed import encoder_rate, stop
from p100s_jog import P3_FORCE_JOG, RtuDrive, require_still, signed16
from p100s_pr_stage import following_error, inspect, require_configuration


TORQUE_LIMITS = [14, 65522]
SPEED_LIMIT = 6
STAGES = ((2, 3.0, .35), (3, 1.5, .35), (4, 3.0, 2.0))


def check_loaded_speed_ramp(drive, log, report, direction, cancelled, faster_feedback=False, slower_integral=False,
                            direct_four=False, torque_cap=14, lower_torque_bandwidth=False,
                            direct_reference_rpm=4, terminal_jog=False, lower_speed_gain=False,
                            terminal_integral_ms=300):
    before = inspect(drive)
    report['before'] = before
    require_configuration(before, staged=False)
    if (sum((faster_feedback, slower_integral, direct_four)) > 1
            and not (faster_feedback and not slower_integral and terminal_jog and lower_speed_gain
                     and direction == -1 and direct_reference_rpm == 3 and torque_cap == 14)):
        raise ValueError('Unsupported speed profile combination')
    if (direction not in (-1, 1)
            or (torque_cap != 14 and (torque_cap != 15 or not direct_four))
            or (lower_torque_bandwidth and (not direct_four or (torque_cap == 15 and direct_reference_rpm != 3 and not terminal_jog)))
            or (direct_reference_rpm not in (3, 4, 5))
            or (direct_reference_rpm != 4 and not lower_torque_bandwidth)
            or (terminal_jog and (not direct_four or direct_reference_rpm == 5
                                 or (direct_reference_rpm == 3 and not lower_speed_gain)
                                 or (torque_cap == 15 and direct_reference_rpm == 4
                                     and (direction != -1 or not lower_torque_bandwidth))))
            or (lower_speed_gain and (not terminal_jog or not lower_torque_bandwidth
                                     or (direction == -1 and (direct_reference_rpm != 3 or torque_cap != 14))))
            or (terminal_integral_ms != 300 and (terminal_integral_ms != 450 or not lower_speed_gain
                                                 or direct_reference_rpm != 4))
            or before['monitor']['mode'] != 1 or before['monitor']['outputs'] != 18
            or drive.read(34, 2) != TORQUE_LIMITS):
        raise RuntimeError('Expected disabled internal speed mode and the known symmetric torque cap')

    def check_cancel():
        if cancelled.is_set() or log.error:
            raise RuntimeError('Camera cancelled trial or journal failed')

    check_cancel()
    settings = {8: 125} if faster_feedback else {6: 300} if slower_integral else {}
    if direct_four:
        settings = {5: 300 if lower_speed_gain else 450, 6: terminal_integral_ms, 42: 500}
        if faster_feedback:
            settings[8] = 125
    if lower_torque_bandwidth:
        settings[7] = 80
    if terminal_jog:
        settings.update({21: direct_reference_rpm, 22: 5})
    originals = dict(before['pa'])
    if torque_cap == 15:
        settings.update({34: 15, 35: 65521})
        originals.update(dict(zip((34, 35), TORQUE_LIMITS)))
    stages = ((direct_reference_rpm, 8.0, 5.0),) if direct_four else STAGES
    speed_limit = 5 if direct_reference_rpm == 3 else SPEED_LIMIT
    jog_source = 'terminal_jogp' if direction == 1 else 'terminal_jogn'
    report.update(samples=[], commands=[], status='failed',
                  feedback_filter_percent=settings.get(8, before['pa'][8]),
                  speed_integral_ms=settings.get(6, before['pa'][6]), temporary_settings=settings,
                  torque_cap_percent=torque_cap, command_source=jog_source if terminal_jog else 'internal_speed')
    try:
        drive.write(23, speed_limit)
        for address, value in settings.items():
            if address == 21:
                RtuDrive.write(drive, address, value)
            else:
                drive.write(address, value)
        if drive.read(34, 2) != [torque_cap, (-torque_cap) & 0xffff]:
            raise RuntimeError('Symmetric torque cap readback mismatch')
        check_cancel()
        report['enable_sent'] = True
        drive.write(53, 1)
        origin = before['monitor']['encoder_words'][0]
        for _ in range(3):
            check_cancel()
            sample = drive.monitor()
            require_still(sample)
            delta = (sample['encoder_words'][0] - origin + 32768) % 65536 - 32768
            if sample['mode'] != 1 or sample['outputs'] != 26 or abs(delta) > 32:
                raise RuntimeError('Zero-reference enable readback changed')
        started = time.monotonic()
        previous = sample, started
        for reference, budget, required_tracking in stages:
            if slower_integral and reference == 2:
                budget = 6.0
            check_cancel()
            step_start = time.monotonic()
            deadline = step_start + budget
            report['trigger_sent'] = True
            report['commands'].append({'monotonic': step_start, 'reference_rpm': direction * reference})
            log.event('loaded_speed_reference', reference_rpm=direction * reference)
            if terminal_jog:
                RtuDrive.write(drive, P3_FORCE_JOG, 32 if direction == 1 else 64)
            else:
                drive.write(24, direction * reference)
            tracking_since = None
            stalled_since = None
            progress_samples = 0
            while True:
                check_cancel()
                sample = drive.monitor()
                stamp = time.monotonic()
                rate = encoder_rate(previous[0]['encoder_words'], sample['encoder_words'], stamp - previous[1])
                previous = sample, stamp
                sample.update(monotonic=stamp, elapsed_s=stamp - started, reference_rpm=direction * reference,
                              encoder_estimated_motor_rpm=rate, following_error_raw=following_error(sample),
                              torque_raw=signed16(sample['raw'][7]))
                report['samples'].append(sample)
                log.event('loaded_speed_feedback', **sample)
                if sample['alarm'] or sample['mode'] != 1 or sample['inputs'] or sample['outputs'] != 26:
                    raise RuntimeError('Alarm or runtime control state changed')
                feedback = direction * sample['speed_rpm']
                signed_rate = direction * rate
                speed_guard = min(reference + 2, speed_limit)
                if not (-1 <= feedback < speed_guard and -1 <= signed_rate < speed_guard):
                    raise RuntimeError('Speed or direction guard crossed')
                if direct_four and abs(sample['torque_raw']) >= torque_cap and abs(rate) < .1 and feedback == 0:
                    if stalled_since is None:
                        stalled_since = stamp
                    elif stamp - stalled_since >= .8:
                        raise RuntimeError('Sustained stall at the verified torque limit')
                else:
                    stalled_since = None
                making_progress = .12 <= signed_rate <= reference + 1 and abs(sample['torque_raw']) < 14
                progress_samples = progress_samples + 1 if making_progress else 0
                if stamp >= deadline:
                    if reference != 2 or deadline > step_start + budget or progress_samples < 3:
                        raise RuntimeError(f'{reference} motor RPM did not track within the guarded interval')
                    deadline += 1
                    log.event('loaded_speed_settling_extension', reference_rpm=direction * reference, extension_s=1)
                if abs(feedback - reference) <= 1 and abs(signed_rate - reference) <= 1:
                    if tracking_since is None:
                        tracking_since = stamp
                    if stamp - tracking_since >= required_tracking:
                        report['tracking_interval_monotonic'] = [tracking_since, stamp]
                        break
                else:
                    tracking_since = None
    except BaseException as exc:
        report['trial_error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        try:
            report['stop'] = stop(drive, log)
        except RuntimeError:
            if drive.monitor()['alarm'] != 1:
                raise
            record_overspeed_recovery(drive, log, report)
            report['stop'] = stop(drive, log)
        drive.write(23, before['pa'][23])
        for address in reversed(settings):
            if address == 21:
                RtuDrive.write(drive, address, originals[address])
            else:
                drive.write(address, originals[address])
        after = inspect(drive)
        report['after'] = after
        require_configuration(after, staged=False)
        if after['monitor']['mode'] != 1 or after['monitor']['outputs'] != 18 or drive.read(34, 2) != TORQUE_LIMITS:
            raise RuntimeError('Post-stop profile or torque limit readback changed')
    report['status'] = 'speed_ramp_motor_tracking_verified'
