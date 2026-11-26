"""One supervised comparison of preselected torque versus a live TRQ1 step."""
import time

from p100s_internal_speed import check_sustained_lag, encoder_phase_delta
from p100s_internal_torque_probe import BASE, MODE, TORQUE, FastProbeDrive, still, verify
from p100s_jog import signed16
from p100s_pr_stage import encoder_count
from p100s_zero_selector_probe import TRQ1, TRQ1_ON


PULSE_S = .80
TOTAL_ENABLE_S = 1.40
ORIGIN_MATCH = 96
RELEASE_COUNTS = 55
RELEASE_BY_S = .58
RECOVERY_S = .56


class ComparisonDrive(FastProbeDrive):
    allowed = {4: {1, 2}, 32: {0, 1}, 50: {6, 3000}, 53: {0}, 65: {0, TORQUE}}
    stop_writes = FastProbeDrive.stop_writes | {(TRQ1, 0), (65, 0)}

    def __init__(self, port, journal):
        super().__init__(port, journal)
        self.live_start = None

    def exchange(self, request):
        if request[1] == 6:
            command = (int.from_bytes(request[2:4], 'big'), int.from_bytes(request[4:6], 'big'))
            if self.live_start is None:
                permitted = (command[1] in self.allowed.get(command[0], ()) or
                             command in ((TRQ1, 0), (TRQ1, TRQ1_ON), (60, 1)))
            else:
                permitted = (command in ((53, 1), (TRQ1, TRQ1_ON)) and
                             time.perf_counter() - self.live_start < TOTAL_ENABLE_S)
            if not permitted:
                raise ValueError('Write outside the bounded torque comparison')
        elif request[1] != 3:
            raise ValueError('Unexpected RTU function for torque comparison')
        return super().exchange(request)

    def selector(self, value):
        if self.live_start is None and self.read(53) != [0]:
            raise RuntimeError('Selector cleanup or preload requires disabled PA53')
        request = self._frame(TRQ1, value)
        if self.exchange(request) != request:
            raise RuntimeError('Selector acknowledgement mismatch')


class ReleaseDrive(ComparisonDrive):
    """Permit one live selector clear during the dedicated release experiment."""

    _release_pending = False
    _release_used = False

    def exchange(self, request):
        if (self._release_pending and self.live_start is not None
                and time.perf_counter() - self.live_start < TOTAL_ENABLE_S
                and request == self._frame(TRQ1, 0)):
            self._release_pending = False
            return FastProbeDrive.exchange(self, request)
        return super().exchange(request)

    def release(self):
        if self.live_start is None or self._release_used:
            raise RuntimeError('Release requires an active pulse')
        self._release_used = True
        self._release_pending = True
        try:
            self.selector(0)
        finally:
            self._release_pending = False


def disabled_reference(drive, selector, reference):
    if drive.read(53) != [0] or drive.read(0x10f, 5) != [0, selector, 0, 0, 0]:
        raise RuntimeError('Unexpected enable or selector state during disabled reference check')
    stable = []
    deadline = time.perf_counter() + 1.25
    while time.perf_counter() < deadline:
        sample = drive.monitor()
        still(sample, 2)
        if sample['raw'][7]:
            raise RuntimeError('Nonzero torque feedback while disabled')
        if sample['raw'][12] == reference:
            stable.append(sample)
            if len(stable) == 3:
                positions = [encoder_count(row) for row in stable]
                if max(positions) - min(positions) > 8:
                    raise RuntimeError('Disabled encoder was not stationary')
                return stable
        else:
            stable.clear()
    raise RuntimeError('Disabled reference did not settle')


def pulse(drive, arm, camera, preflight, origin, *, live_step, release=False, matched_origin=None):
    arm.update(origin=origin, samples=[], stop_samples=[])
    preflight()
    camera.check()
    start = time.perf_counter()
    previous_time, previous_position = start, origin
    drive.live_start = start
    arm['enable_request_monotonic_ns'] = time.monotonic_ns()
    arm['enable_attempted'] = True
    trigger = start

    def observe(phase, zero=False):
        nonlocal previous_time, previous_position
        camera.check()
        sample = drive.monitor()
        now = time.perf_counter()
        position = encoder_count(sample)
        elapsed, gap = now - trigger, now - previous_time
        tq, reference = signed16(sample['raw'][7]), signed16(sample['raw'][12])
        estimate = encoder_phase_delta(previous_position, position) * 60 / (131072 * gap) if gap > .01 else None
        entry = {**sample, 'phase': phase, 'elapsed_s': elapsed, 'from_enable_s': now - start,
                 'sample_monotonic_ns': time.monotonic_ns(), 'delta_counts': encoder_phase_delta(origin, position),
                 'estimated_rpm': estimate, 'torque_pct': tq, 'torque_reference_raw': reference}
        arm['samples'].append(entry)
        drive.journal.event('torque_start_comparison_feedback', **entry)
        previous_time, previous_position = now, position
        if (sample['mode'] != 2 or sample['alarm'] or sample['inputs'] or not sample['outputs'] & 8
                or drive.journal.error or estimate is None or gap > .26 or now - start >= TOTAL_ENABLE_S
                or max(abs(sample['speed_rpm']), abs(estimate)) >= 6 or not -1 <= tq <= 14
                or not 0 <= reference <= 12 or not -16 <= entry['delta_counts'] <= 192):
            raise RuntimeError('Feedback, speed, time or displacement guard stopped the comparison')
        if zero and (tq or reference or sample['speed_rpm'] or abs(entry['delta_counts']) > 8):
            raise RuntimeError('Enabled zero reference did not stay at rest')
        return entry

    try:
        drive.enable_ack()
        if live_step:
            first = observe('zero_dwell', zero=True)
            if drive.read(53) != [1]:
                raise RuntimeError('PA53 did not confirm enabled zero dwell')
            observe('zero_dwell', zero=True)
            last = observe('zero_dwell', zero=True)
            if matched_origin is not None:
                offsets = [row['delta_counts'] for row in arm['samples']]
                if (max(offsets) - min(offsets) > 2
                        or abs(encoder_phase_delta(matched_origin, encoder_count(last))) > 16):
                    raise RuntimeError('Matched zero-reference dwell did not stay in the phase window')
                optical = camera.stationary_between(first['sample_monotonic_ns'], last['sample_monotonic_ns'])
                if optical is None:
                    raise RuntimeError('Matched zero-reference dwell lacks optical stillness')
                arm['zero_optical'] = optical
                preflight()
            camera.check()
            trigger = time.perf_counter()
            arm['step_request_monotonic_ns'] = time.monotonic_ns()
            drive.selector(TRQ1_ON)
        else:
            arm['step_request_monotonic_ns'] = arm['enable_request_monotonic_ns']
        needs_live_readback = live_step
        lag_window = None
        stalled_since = None
        while time.perf_counter() - trigger < PULSE_S:
            entry = observe('nonzero_window')
            elapsed = entry['elapsed_s']
            rate = entry['estimated_rpm']
            lag_window = check_sustained_lag(lag_window, elapsed, entry['delta_counts'], rate, '+12% torque')
            if entry['torque_pct'] == 14 and abs(rate) < 1:
                stalled_since = elapsed if stalled_since is None else stalled_since
                if elapsed - stalled_since >= .35:
                    raise RuntimeError('Torque reached its limit without sustained progress')
            else:
                stalled_since = None
            if entry['delta_counts'] >= 128:
                arm['end_reason'] = 'displacement_gate'
                break
            if release and (entry['delta_counts'] >= RELEASE_COUNTS or entry['elapsed_s'] >= RELEASE_BY_S):
                travel = [row['delta_counts'] for row in arm['samples'][-3:]]
                if (entry['delta_counts'] < 24 or entry['torque_pct'] <= 0 or len(travel) != 3
                        or not travel[0] < travel[1] < travel[2]):
                    raise RuntimeError('Insufficient forward preload for a release observation')
                arm['end_reason'] = 'release_to_zero'
                break
            if needs_live_readback:
                if drive.read(0x10f, 5) != [0, TRQ1_ON, 0, 0, 0]:
                    raise RuntimeError('Live torque selector readback mismatch')
                arm['live_selector_verified'] = True
                needs_live_readback = False
        arm.setdefault('end_reason', 'time_window')
        if needs_live_readback:
            raise RuntimeError('Live selector did not complete its independent readback')
        if not any(row['phase'] == 'nonzero_window' and row['torque_reference_raw'] > 0 for row in arm['samples']):
            raise RuntimeError('No positive command was observed during the nonzero window')
        if release and arm['end_reason'] == 'release_to_zero':
            camera.check()
            release_start = time.perf_counter()
            arm['zero_request_monotonic_ns'] = time.monotonic_ns()
            drive.release()
            entry = observe('enabled_recovery')
            if entry['delta_counts'] >= 128:
                arm['recovery_end_reason'] = 'displacement_gate'
            else:
                if drive.read(0x10f, 5) != [0]*5:
                    raise RuntimeError('Live zero selector readback mismatch')
                arm['live_zero_verified'] = True
                while time.perf_counter() - release_start < RECOVERY_S:
                    entry = observe('enabled_recovery')
                    if entry['delta_counts'] >= 128:
                        arm['recovery_end_reason'] = 'displacement_gate'
                        break
                arm.setdefault('recovery_end_reason', 'time_window')
    finally:
        arm['disable_request_monotonic_ns'] = time.monotonic_ns()
        drive.live_start = None
        drive.write(53, 0)
        for _ in range(4):
            sample = drive.monitor()
            arm['stop_samples'].append({**sample, 'sample_monotonic_ns': time.monotonic_ns()})
            if sample['outputs'] & 8 or sample['alarm'] or sample['inputs']:
                raise RuntimeError('Stop feedback still enabled or faulted')
        still(sample, 2)
        if abs(encoder_phase_delta(encoder_count(arm['stop_samples'][-2]), encoder_count(sample))) > 8:
            raise RuntimeError('Stopped encoder did not settle')
        arm['stop_verified'] = True
        camera.mark_post_stop()


def compare(drive, report, preflight, camera_factory, expected_origin, *, release=False, match_stopped=None):
    """Run at most one pulse per arm. Always return the drive to the verified baseline."""
    if release and not isinstance(drive, ReleaseDrive):
        raise ValueError('Release check requires its dedicated register allowlist')
    if release and match_stopped is not None:
        raise ValueError('Matched start comparison uses a single live torque step')
    preflight()
    report['before'] = verify(drive, BASE, 1, expected_origin, tolerance=16)
    if drive.read(0x100, 4) != [1, 2, 3, 4]:
        raise RuntimeError('Physical DI mapping changed')
    report.update(status='not_enabled', arms=[])
    try:
        for address, value in ((50, 6), (32, 1), (4, 2)):
            drive.write(address, value)
        drive.restart(2, report.setdefault('stage_restart', {}))
        report['staged'] = verify(drive, MODE, 2, expected_origin, tolerance=16)
        if match_stopped is not None:
            report['post_restart_match'] = match_stopped(encoder_count(report['staged']['monitor']))
            if not report['post_restart_match'].get('start_matched'):
                raise RuntimeError('Encoder, optical position or approach could not be paired after mode restart')
        drive.write(65, TORQUE)
        if drive.read(64, 4) != [0, TORQUE, 0, 0]:
            raise RuntimeError('Unexpected torque presets')
        first_origin = None
        if match_stopped is not None:
            conditions = (('matched_enabled_zero_then_step', 0, 0),)
        elif release:
            conditions = (('preselected_then_live_zero', TRQ1_ON, 11),)
        else:
            conditions = (('preselected', TRQ1_ON, 11), ('enabled_zero_then_step', 0, 0))
        for label, selector, reference in conditions:
            preflight()
            drive.selector(selector)
            frames = disabled_reference(drive, selector, reference)
            with camera_factory(label) as camera:
                latest = drive.monitor()
                still(latest, 2)
                origin = encoder_count(latest)
                match_origin = expected_origin if first_origin is None else first_origin
                tolerance = 16 if first_origin is None else ORIGIN_MATCH
                if (latest['raw'][12] != reference or latest['raw'][7]
                        or abs(origin - encoder_count(frames[-1])) > 8
                        or abs(origin - match_origin) > tolerance or drive.read(53) != [0]):
                    raise RuntimeError('Arm did not match its verified reference or origin')
                if drive.read(23)[0] != 6 or drive.read(50)[0] != 6 or drive.read(34, 2) != [14, 65522]:
                    raise RuntimeError('Speed or torque limits changed before enabling')
                if first_origin is None:
                    first_origin = origin
                arm = {'label': label, 'disabled_reference': frames, 'camera_session': str(camera.session)}
                report['arms'].append(arm)
                matched_origin = None if match_stopped is None else expected_origin
                if matched_origin is not None:
                    camera.arm_stationary()
                pulse(drive, arm, camera, preflight, origin, live_step=selector == 0,
                      release=release, matched_origin=matched_origin)
        if release:
            report['status'] = 'release_observed' if arm.get('live_zero_verified') else 'release_not_confirmed'
        else:
            report['status'] = 'comparison_complete'
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='comparison_aborted', error=str(exc))
    finally:
        try:
            if any(a.get('enable_attempted') and not a.get('stop_verified') for a in report['arms']):
                drive.write(53, 0)
            sample = drive.monitor()
            still(sample, None)
            if drive.read(53) != [0]:
                raise RuntimeError('Cannot restore until enable is zero')
            if drive.read(65) != [0]:
                drive.write(65, 0)
            if drive.read(TRQ1) != [0]:
                drive.selector(0)
            for address, value in ((4, 1), (32, 0)):
                if drive.read(address) != [value]:
                    drive.write(address, value)
            if sample['mode'] != 1:
                drive.restart(1, report.setdefault('restore_restart', {}))
            if drive.read(50) != [3000]:
                drive.write(50, 3000)
            report['restored'] = verify(drive, BASE, 1)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status='restoration_unverified', restore_error=str(exc))
