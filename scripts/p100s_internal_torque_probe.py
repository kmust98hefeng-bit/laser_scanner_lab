"""One guarded torque-mode start probe. Import and supply a site check; no CLI motion."""
import struct
import time

from p100s_jog import RtuDrive, crc16, require_still, signed16
from p100s_pr_stage import encoder_count


BASE = {2: 8028, 4: 1, 7: 100, 23: 6, 24: 0, 32: 0, 34: 14, 35: 65522, 50: 3000,
        53: 0, 54: 0, 60: 0, 64: 0, 65: 0, 66: 0, 67: 0}
TORQUE = 12
MODE = {**BASE, 4: 2, 32: 1, 50: 6}
MOTION_WINDOW_S = .80


class ProbeDrive(RtuDrive):
    stop_writes = RtuDrive.stop_writes | {(64, 0)}
    allowed = {4: {1, 2}, 7: {100, 125}, 32: {0, 1}, 50: {6, 3000}, 53: {0, 1}, 64: {0, TORQUE}}

    @staticmethod
    def _frame(address, value):
        body = struct.pack('>BBHH', 1, 6, address, value)
        return body + struct.pack('<H', crc16(body))

    def write(self, address, value):
        if value not in self.allowed.get(address, ()):
            raise ValueError('Outside the bounded torque probe register map')
        if address != 53 and self.read(53)[0] != 0:
            raise RuntimeError('Torque configuration writes require a disabled drive')
        if (address, value) == (7, 125):
            still(self.monitor(), None)
            if (self.read(4)[0] != 2 or self.read(32)[0] != 1 or self.read(50)[0] != 6
                    or self.read(23)[0] != 6 or self.read(34, 2) != [14, 65522]
                    or self.read(64, 4) != [0]*4):
                raise RuntimeError('PA7 comparison requires the disabled zero-torque profile')
        request = self._frame(address, value)
        if self.exchange(request) != request or self.read(address)[0] != value:
            raise RuntimeError(f'Write or readback mismatch at PA{address}')

    def restart(self, mode, report):
        if self.read(53)[0] or self.read(60)[0]:
            raise RuntimeError('Soft restart requires disabled outputs and idle PA60')
        still(self.monitor(), None)
        try:
            request = self._frame(60, 1)
            report['restart_ack_matched'] = self.exchange(request) == request
        except (RuntimeError, OSError) as exc:
            report['restart_ack_error'] = str(exc)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            try:
                identity, sample = self.read(71, 3), self.monitor()
            except (RuntimeError, OSError):
                time.sleep(.2)
                continue
            if identity != [1, 96, 0]:
                raise RuntimeError('Wrong drive or communication profile after restart')
            still(sample, None)
            if sample['mode'] == mode:
                report['monitor'] = sample
                return
            time.sleep(.2)
        raise RuntimeError('Requested runtime mode did not appear while disabled')


class FastProbeDrive(ProbeDrive):
    """Capture the first feedback earlier at the verified 9600 baud."""

    def exchange(self, request):
        if request[1] != 3:
            return super().exchange(request)
        self.port.reset_input_buffer()
        self.journal.event('tx_attempt', hex=request.hex(), function=3)
        if self.port.write(request) != len(request):
            raise RuntimeError('Incomplete serial read request')
        # This USB adapter handles line direction. The CRC-valid slave reply
        # proves the request left the transmit queue; don't poll it in 50 ms steps.
        deadline = time.perf_counter() + self.response_timeout
        reply = bytearray()
        expected = 3
        while len(reply) < expected and time.perf_counter() < deadline:
            reply.extend(self.port.read(expected - len(reply)))
            if len(reply) >= 3 and expected == 3:
                expected = 5 if reply[1] & 0x80 else 5 + reply[2]
                if expected > 255:
                    raise RuntimeError('Oversize RTU reply')
        self.journal.event('rx', hex=reply.hex())
        time.sleep(.005)
        if (len(reply) != expected or len(reply) < 5 or reply[0] != 1 or reply[1] != 3
                or crc16(reply[:-2]) != int.from_bytes(reply[-2:], 'little')):
            raise RuntimeError('No complete CRC-valid function 03 reply')
        return bytes(reply)

    def enable_ack(self):
        """Take the first guarded monitor before the separate PA53 readback."""
        request = self._frame(53, 1)
        if self.exchange(request) != request:
            raise RuntimeError('Enable acknowledgement mismatch')

    def monitor(self):
        # Read through the alarm word; the trailing register is not used.
        raw = self.read(0x1000, 20)
        return {'speed_rpm': signed16(raw[0]), 'position_words': raw[1:3],
                'mode': raw[9], 'speed_command_raw': signed16(raw[11]),
                'encoder_words': raw[13:15], 'inputs': raw[15], 'outputs': raw[16],
                'bus_voltage_raw': raw[18], 'alarm': raw[19], 'raw': raw}


def still(sample, mode):
    require_still(sample)
    if sample['outputs'] & 8 or (mode is not None and sample['mode'] != mode):
        raise RuntimeError('Expected disabled drive in the requested mode')


def verify(drive, expected, mode, origin=None, tolerance=8):
    if drive.read(71, 3) != [1, 96, 0]:
        raise RuntimeError('Unexpected drive identity or communication parameters')
    values = {address: drive.read(address)[0] for address in expected}
    if values != expected or drive.read(0x10f, 5) != [0]*5 or drive.read(0x11e, 2) != [0, 0]:
        raise RuntimeError('Torque mode settings or forced inputs do not match the expected state')
    frames = [drive.monitor() for _ in range(3)]
    reference = encoder_count(frames[0]) if origin is None else origin
    for sample in frames:
        still(sample, mode)
        if abs(encoder_count(sample) - reference) > tolerance:
            raise RuntimeError('Encoder shifted during disabled preflight')
    return {'parameters': values, 'monitor': frames[-1]}


def pulse(drive, report, preflight, torque, origin):
    preflight()
    early = isinstance(drive, FastProbeDrive)
    now_s = time.perf_counter if early else time.monotonic
    start = now_s()
    report.update(command_pct=torque, origin_count=origin, samples=[], stop_samples=[])
    previous_t, previous_p = start, origin
    try:
        report['enable_attempted'] = True
        if early:
            drive.enable_ack()
            report['enable_ack_s'] = now_s() - start
        else:
            drive.write(53, 1)
            report['enable_readback_s'] = now_s() - start
        while now_s() - start < (.65 if torque == 0 else MOTION_WINDOW_S):
            sample = drive.monitor()
            now = now_s()
            p = encoder_count(sample)
            gap = now - previous_t
            estimate = (p - previous_p)*60/(131072*gap) if gap > .01 else None
            tq = signed16(sample['raw'][7])
            row = {**sample, 'elapsed_s': now-start, 'delta_counts': p-origin,
                   'estimated_rpm': estimate, 'torque_pct': tq}
            report['samples'].append(row)
            drive.journal.event('torque_probe_feedback', **row)
            if (sample['mode'] != 2 or sample['alarm'] or sample['inputs'] or not sample['outputs'] & 8
                    or drive.journal.error or abs(tq) > 14 or (torque and tq < -1) or estimate is None
                    or gap > (.38 if len(report['samples']) == 1 else .20)
                    or max(abs(sample['speed_rpm']),abs(estimate)) >= 6):
                raise RuntimeError('Torque probe feedback or speed guard stopped the pulse')
            if not torque and (abs(tq) > 1 or sample['speed_rpm'] or abs(p-origin) > 8):
                raise RuntimeError('Zero torque check did not stay at rest')
            if torque and not -16 <= p-origin < 128:
                report['end_reason'] = 'forward_displacement_gate' if p-origin >= 128 else 'unexpected_direction'
                break
            if early and len(report['samples']) == 1:
                if drive.read(53)[0] != 1:
                    raise RuntimeError('Enable register did not agree with the guarded first frame')
                report['enable_readback_s'] = now_s() - start
            previous_t, previous_p = now,p
        report.setdefault('end_reason', 'time_window')
        if not torque and len(report['samples']) < 4:
            raise RuntimeError('Insufficient zero-torque telemetry')
    finally:
        stop = now_s()
        report['disable_requested_s'] = stop-start
        for attempt in range(2):
            try:
                drive.write(53, 0)
                sample = drive.monitor()
                if sample['outputs'] & 8:
                    raise RuntimeError('Output remains enabled')
                report['stop_samples'].append({**sample,'after_disable_request_s': now_s()-stop})
                for _ in range(4):
                    sample = drive.monitor()
                    if sample['outputs'] & 8:
                        raise RuntimeError('Output re-enabled during stop observation')
                    report['stop_samples'].append({**sample,'after_disable_request_s': now_s()-stop})
                still(sample, 2)
                if abs(encoder_count(sample)-encoder_count(report['stop_samples'][-2])) > 8:
                    raise RuntimeError('Stopped encoder not settled')
                report['stop_verified'] = True
                break
            except (RuntimeError, OSError) as exc:
                report.setdefault('stop_errors',[]).append(str(exc))
        else:
            raise RuntimeError('Could not verify disabling and settling the drive')


def run(drive, report, preflight, expected_origin, *, torque_filter=100, comparison_origin=None):
    """Require a caller that verifies the current one-shot authorization and site records."""
    if torque_filter not in (100, 125) or (torque_filter == 125 and comparison_origin is None):
        raise ValueError('PA7=125 comparison requires a baseline origin')
    preflight()
    before = report['before'] = verify(drive, BASE, 1, expected_origin, tolerance=16)
    start_count = encoder_count(before['monitor'])
    if comparison_origin is not None and abs(start_count - comparison_origin) > 96:
        raise RuntimeError('Stopped encoder is outside the comparison window')
    mode_settings = {**MODE, 7: torque_filter}
    report.update(status='not_enabled', pa7=torque_filter, comparison_origin=comparison_origin)
    try:
        for address,value in ((50, 6), (32, 1), (4, 2)):
            preflight()
            drive.write(address, value)
        if torque_filter != BASE[7]:
            preflight()
            drive.write(7, torque_filter)
        drive.restart(2, report.setdefault('to_torque_mode',{}))
        report['disabled_zero'] = verify(drive, mode_settings, 2, start_count, tolerance=16)
        zero = report['zero_pulse'] = {}
        origin = encoder_count(report['disabled_zero']['monitor'])
        pulse(drive, zero, preflight, 0, origin)
        report['disabled_after_zero'] = verify(drive, mode_settings, 2, origin)
        report['status'] = 'zero_verified'
        preflight()
        drive.write(64, TORQUE)
        armed = report['disabled_with_torque_command'] = verify(drive, {**mode_settings,64:TORQUE}, 2, origin)
        armed_origin = encoder_count(armed['monitor'])
        if comparison_origin is not None and abs(armed_origin - comparison_origin) > 96:
            raise RuntimeError('Encoder left the comparison window before enable')
        report['status'] = 'loaded_command_attempted'
        pulse(drive, report.setdefault('torque_pulse',{}), preflight, TORQUE, armed_origin)
        report['status'] = 'torque_pulse_complete'
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = str(exc)
    finally:
        try:
            try:
                sample = drive.monitor()
                enabled = bool(sample['outputs'] & 8 or drive.read(53)[0])
            except (RuntimeError, OSError):
                enabled = True
            if enabled:
                drive.write(53, 0)
            # Clear dormant torque before touching the mode, even on an alarm.
            if drive.read(64)[0]:
                drive.write(64, 0)
            sample = drive.monitor()
            still(sample, None)
            if drive.read(7)[0] != BASE[7]:
                drive.write(7, BASE[7])
            for address,value in ((4,1),(32,0)):
                if drive.read(address)[0] != value:
                    drive.write(address, value)
            if sample['mode'] != 1:
                drive.restart(1, report.setdefault('to_speed_mode',{}))
            if drive.read(50)[0] != BASE[50]:
                drive.write(50, BASE[50])
            report['restored'] = verify(drive, BASE, 1)
        except (Exception, KeyboardInterrupt) as exc:
            report['restore_error'] = str(exc)
            report['status'] = 'restoration_unverified'
