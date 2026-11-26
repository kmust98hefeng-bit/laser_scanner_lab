"""One documented PA61 clear pulse after verified disabled stop, for Err1 only."""
import struct
import time

from p100s_jog import crc16


def record_overspeed_recovery(drive, log, trial):
    recovery = {}
    trial['alarm_recovery'] = recovery
    try:
        clear_overspeed(drive, log, recovery)
    except Exception as exc:
        recovery['error'] = f'{type(exc).__name__}: {exc}'
    log.event('overspeed_recovery_result', **recovery)


def clear_overspeed(drive, log, report):
    report.update(status='failed', clear_attempted=False)
    if drive.read(71, 3) != [1, 96, 0] or drive.read(1, 2) != [1, 8028]:
        raise RuntimeError('Unexpected drive fingerprint')
    if (drive.read(53)[0] or drive.read(24)[0] or drive.read(0x10f, 5) != [0] * 5
            or drive.read(0x11e, 2) != [0, 0] or drive.read(0x117) != [8]):
        raise RuntimeError('Alarm clear requires disabled drive and cleared control requests')
    before = drive.monitor()
    report['before'] = before
    if before['mode'] not in (0, 1):
        raise RuntimeError('Unexpected running mode')
    if before['mode'] == 0:
        paths = drive.read(0x200, 26)
        if any(paths[index] for index in range(2, 26) if index % 3 != 1):
            raise RuntimeError('Alarm clear requires all Pr displacements zero')
    origin = before['encoder_words'][0]

    def stationary(sample):
        delta = (sample['encoder_words'][0] - origin + 32768) % 65536 - 32768
        if (sample['speed_rpm'] or sample['inputs'] or sample['outputs'] & 8 or abs(delta) > 8
                or sample['mode'] != before['mode'] or sample['alarm'] not in (0, 1)):
            raise RuntimeError('Stationary disabled state or fault identity changed')

    stationary(before)
    if before['alarm'] == 0:
        report['status'] = 'no_alarm_to_clear'
        return
    samples = []
    report['stationary_before'] = samples
    for _ in range(3):
        sample = drive.monitor()
        stationary(sample)
        samples.append(sample)
        if sample['alarm'] == 0:
            report['status'] = 'alarm_already_cleared'
            return
        time.sleep(.1)
    if drive.read(61)[0] != 0:
        raise RuntimeError('PA61 is already active; no second clear pulse sent')

    def write_clear(value):
        body = struct.pack('>BBHH', 1, 6, 61, value)
        request = body + struct.pack('<H', crc16(body))
        return drive.exchange(request) == request

    if getattr(log, 'error', None):
        raise RuntimeError('Journal is unavailable')
    log.event('pr_before_overspeed_clear', **before)
    if getattr(log, 'error', None):
        raise RuntimeError('Could not record pre-clear state')
    report['clear_attempted'] = True
    try:
        report['clear_ack_matched'] = write_clear(1)
    except (RuntimeError, OSError) as exc:
        report['clear_ack_error'] = str(exc)

    if drive.read(61)[0] != 0:
        if not write_clear(0) or drive.read(61)[0] != 0:
            raise RuntimeError('PA61 did not return to zero')
    for _ in range(5):
        sample = drive.monitor()
        stationary(sample)
        report['after'] = sample
        if sample['alarm'] == 0:
            if drive.read(53)[0] or drive.read(24)[0] or drive.read(0x10f, 5) != [0] * 5:
                raise RuntimeError('Control requests changed after clearing the alarm')
            report['status'] = 'overspeed_alarm_cleared_disabled'
            return
        time.sleep(.1)
    report['status'] = 'overspeed_alarm_still_present'
