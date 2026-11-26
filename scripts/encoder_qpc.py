"""Read-only encoder requests with host serial transaction timing.

No claim of hardware-latched encoder time: request/first-byte timing must be
checked optically. 8N2 at 9600 has eleven bits per byte.
"""
import time
from p100s_internal_speed import encoder_phase


class TimedSerialPort:
    def __init__(self, port):
        self.port = port
        self.transaction = None

    def __getattr__(self, name):
        return getattr(self.port, name)

    def write(self, data):
        t = self.transaction
        if t is not None:
            t['wire_write_start_ns'] = time.perf_counter_ns()
            t['request_hex'] = data.hex()
        count = self.port.write(data)
        if t is not None:
            t['wire_write_end_ns'] = time.perf_counter_ns()
        return count

    def read(self, count):
        before = time.perf_counter_ns()
        data = self.port.read(count)
        after = time.perf_counter_ns()
        t = self.transaction
        if t is not None and data:
            if 'first_byte_ns' not in t:
                t['first_byte_wait_start_ns'] = before
                t['first_byte_ns'] = after
            t['last_byte_ns'] = after
        return data


def read_timed_encoder(drive):
    port = drive.port
    if not isinstance(port, TimedSerialPort):
        raise TypeError('TimedSerialPort required')
    record = {}
    port.transaction = record
    try:
        words = drive.read(0x100D, 2)
        phase = encoder_phase(words)
        record.update(encoder_words=words, encoder_phase=phase,
                      read_complete_ns=time.perf_counter_ns())
        record['request_wire_end_estimate_ns'] = record['wire_write_start_ns'] + 8 * 11 / 9600 * 1e9
        # USB may deliver all nine response bytes together. Bound response START
        # by completion of the whole CRC-valid response minus its wire duration,
        # not by when Python happened to receive its first byte.
        record['reply_start_latest_ns'] = record['last_byte_ns'] - 9 * 11 / 9600 * 1e9
        record['timing_status'] = 'request/first-response model; USB and register update latency require optical validation'
        return record
    finally:
        port.transaction = None


def main():
    import json
    import serial
    from p100s_jog import Journal, RtuDrive, require_still
    from scanner_app.core import ROOT, run_id
    output = ROOT / 'results/turntable_modbus' / (run_id() + '_encoder_clock_probe')
    output.mkdir(parents=True)
    log = Journal(output / 'serial.jsonl')
    result = {'status': 'started', 'parameter_writes': 0, 'motion_commands': 0, 'samples': []}
    try:
        with serial.Serial('COM3', 9600, bytesize=8, parity='N', stopbits=2,
                           timeout=.01, write_timeout=.3) as connection:
            drive = RtuDrive(TimedSerialPort(connection), log)
            result['before'] = drive.monitor()
            require_still(result['before'])
            if result['before']['outputs'] != 18 or drive.read(53) != [0]:
                raise RuntimeError('Expected disabled baseline')
            for _ in range(30):
                result['samples'].append(read_timed_encoder(drive))
            result['after'] = drive.monitor()
            require_still(result['after'])
        result['status'] = 'read_only_complete'
    except Exception as exc:
        result.update(status='failed', error=repr(exc))
    finally:
        log.close()
        (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(output/'report.json', flush=True)
    print(result['status'], result.get('error',''))


if __name__ == '__main__':
    main()
