"""Qualify TRQ1 switching with every torque preset held at zero.

This module has no motion CLI. The caller supplies the current site preflight.
"""
import time

from p100s_internal_torque_probe import BASE, MODE, FastProbeDrive, still, verify
from p100s_pr_stage import encoder_count


TRQ1 = 0x0110
TRQ1_ON = 0x0010
LIVE_WINDOW_S = 1.35


class ZeroSelectorDrive(FastProbeDrive):
    """Permit only the zero-torque setup, one enable window, and its cleanup."""

    allowed = {4: {1, 2}, 32: {0, 1}, 50: {6, 3000}, 53: {0}}
    stop_writes = FastProbeDrive.stop_writes | {(TRQ1, 0)}

    def __init__(self, port, journal):
        super().__init__(port, journal)
        self.live_start = None

    def exchange(self, request):
        if request[1] == 6:
            address = int.from_bytes(request[2:4], 'big')
            value = int.from_bytes(request[4:6], 'big')
            live = self.live_start is not None and time.perf_counter() - self.live_start < LIVE_WINDOW_S
            if self.live_start is not None:
                permitted = live and (address, value) in ((53, 1), (TRQ1, TRQ1_ON), (TRQ1, 0))
            else:
                permitted = value in self.allowed.get(address, ()) or (address, value) in ((60, 1), (TRQ1, 0))
            if not permitted:
                raise ValueError('Write outside zero selector qualification')
        elif request[1] != 3:
            raise ValueError('Unexpected function for zero selector qualification')
        return super().exchange(request)

    def selector(self, value):
        request = self._frame(TRQ1, value)
        if self.exchange(request) != request:
            raise RuntimeError('Selector acknowledgement mismatch')


def qualify(drive, report, preflight, expected_origin):
    """Stage zero presets, enable once, check both selector states, and restore."""
    preflight()
    report['before'] = verify(drive, BASE, 1, expected_origin, tolerance=16)
    if drive.read(0x100, 4) != [1, 2, 3, 4]:
        raise RuntimeError('Physical DI mapping changed')
    report.update(status='not_enabled', samples=[], stop_samples=[])

    def observe(phase, *, enabled):
        sample = drive.monitor()
        now = time.perf_counter()
        position = encoder_count(sample)
        entry = {**sample, 'phase': phase, 'encoder_count': position}
        previous = report['samples'][-1] if enabled and report['samples'] else None
        if enabled:
            entry['elapsed_s'] = now - drive.live_start
        report['samples' if enabled else 'stop_samples'].append(entry)
        drive.journal.event('zero_selector_feedback', **entry)
        if (sample['mode'] != 2 or sample['alarm'] or sample['inputs'] or sample['speed_rpm']
                or bool(sample['outputs'] & 8) != enabled or sample['raw'][7] or sample['raw'][12]
                or abs(position - origin) > 8 or (enabled and drive.journal.error)
                or (enabled and (entry['elapsed_s'] >= LIVE_WINDOW_S or
                                 entry['elapsed_s'] - (previous['elapsed_s'] if previous else 0) > .30))):
            raise RuntimeError('Zero selector feedback or time guard failed')

    try:
        for address, value in ((50, 6), (32, 1), (4, 2)):
            preflight()
            drive.write(address, value)
        drive.restart(2, report.setdefault('staging_restart', {}))
        report['staged'] = verify(drive, MODE, 2, expected_origin, tolerance=16)
        staged = report['staged']['monitor']
        origin = encoder_count(staged)
        if staged['raw'][7] or staged['raw'][12]:
            raise RuntimeError('Disabled zero-torque profile still shows a nonzero command or output')
        preflight()
        drive.live_start = time.perf_counter()
        report['enable_clock_anchor'] = {'perf_counter': drive.live_start, 'monotonic': time.monotonic()}
        report['enable_attempted'] = True
        try:
            drive.enable_ack()
            observe('zero_before_selection', enabled=True)
            if drive.read(53) != [1]:
                raise RuntimeError('PA53 did not confirm enable')
            observe('zero_before_selection', enabled=True)
            observe('zero_before_selection', enabled=True)
            for selector in (TRQ1_ON, 0):
                drive.selector(selector)
                observe(f'zero_with_selector_{selector}', enabled=True)
                if drive.read(0x10f, 5) != [0, selector, 0, 0, 0]:
                    raise RuntimeError('Selector readback mismatch')
                observe(f'zero_with_selector_{selector}', enabled=True)
        finally:
            report['disable_requested_s'] = time.perf_counter() - drive.live_start
            drive.live_start = None
            drive.write(53, 0)
            for _ in range(3):
                observe('disabled', enabled=False)
            report['stop_verified'] = True
        report['status'] = 'zero_selector_verified'
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='probe_aborted', error=str(exc))
    finally:
        try:
            if report.get('enable_attempted') and not report.get('stop_verified'):
                drive.write(53, 0)
            sample = drive.monitor()
            still(sample, None)
            if drive.read(53) != [0]:
                raise RuntimeError('Cannot restore configuration until PA53 is zero')
            if drive.read(TRQ1) != [0]:
                drive.selector(0)
            if drive.read(64, 4) != [0]*4:
                raise RuntimeError('Torque presets changed during zero selector qualification')
            for address, value in ((4, 1), (32, 0)):
                if drive.read(address) != [value]:
                    drive.write(address, value)
            if sample['mode'] != 1:
                drive.restart(1, report.setdefault('restore_restart', {}))
            if drive.read(50) != [3000]:
                drive.write(50, 3000)
            report['restored'] = verify(drive, BASE, 1, expected_origin, tolerance=16)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status='restoration_unverified', restore_error=str(exc))
