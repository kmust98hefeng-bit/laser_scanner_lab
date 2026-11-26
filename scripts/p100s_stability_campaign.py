"""Run bounded P100S stability trials using motor feedback, with stop on first failure.

Default mode only inspects the drive. Powered trials require a documented site
check and an independently verified stop on host/link failure. The ordinary
workbench motion lock is separate and is never changed here.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import uuid

from p100s_fault_snapshot import ReadOnlyDrive
from p100s_alarm_recovery import record_overspeed_recovery
from p100s_internal_speed import InternalDrive, run, stop
from p100s_jog import Journal, crc16, require_still
from p100s_stability_review import evaluate


ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / 'configs' / 'turntable_motion_guard.json'
SHORT_TRIALS = ((5, 4), (-5, 4)) * 3
SUSTAINED_TRIALS = ((5, 8), (-5, 8))
RESTORE = {4: 1, 21: 10, 22: 1, 23: 10, 24: 0, 53: 0}
BASELINE = {1: 1, 2: 8028, 5: 300, 7: 100, 8: 100, 40: 100, 41: 100, 42: 0, 95: 17, **RESTORE}


class ComparisonDrive(InternalDrive):
    def write(self, address, value):
        bounds = {5: (300, 450), 6: (150, 300, 450), 7: (80, 100)}
        if address not in bounds:
            return super().write(address, value)
        if value not in bounds[address] or self.read(24)[0] or self.read(53)[0]:
            raise RuntimeError('Tuning comparison requires an allowed value and a disabled drive with zero reference')
        sample = self.monitor()
        require_still(sample)
        if sample['outputs'] != 18:
            raise RuntimeError('Tuning comparison requires idle drive outputs')
        body = struct.pack('>BBHH', 1, 6, address, value)
        request = body + struct.pack('<H', crc16(body))
        if self.exchange(request) != request or self.read(address)[0] != value:
            raise RuntimeError(f'PA{address} write ACK or readback mismatch')


def commissioning_records(require_mount=False, require_unloaded=False, loaded_speed_ramp=False, slower_integral=False,
                          direct_four=False, torque_cap=14, terminal_jog=False, small_pr_step=False,
                          motion_baud=9600):
    commissioning = json.loads(GUARD.read_text(encoding='utf-8')).get('automatic_trial', {})
    if require_mount or require_unloaded or loaded_speed_ramp or small_pr_step:
        verified_bauds = commissioning.get('independent_link_loss_stop_verified_bauds')
        if not isinstance(verified_bauds, list) or motion_baud not in verified_bauds:
            raise RuntimeError(f'Independent link-loss stop is not verified at {motion_baud} baud')
    ramp_key = 'loaded_slow_integral_allowed' if slower_integral else 'loaded_speed_ramp_allowed'
    if direct_four:
        ramp_key = 'loaded_direct_four_15_allowed' if torque_cap == 15 else 'loaded_direct_four_allowed'
    if terminal_jog:
        ramp_key = 'loaded_terminal_jog_allowed'
    if loaded_speed_ramp and (require_unloaded or commissioning.get(ramp_key) is not True):
        raise RuntimeError('Coupled speed ramp not enabled by the current commissioning record')
    if small_pr_step and (not require_mount or require_unloaded or loaded_speed_ramp
                          or commissioning.get('small_pr_step_allowed') is not True):
        raise RuntimeError('Small Pr step not enabled by the current commissioning record')
    if (require_mount or require_unloaded) and commissioning.get('mechanical_hold') and not (loaded_speed_ramp or small_pr_step):
        raise RuntimeError(f"Powered tests held: {commissioning['mechanical_hold']}")
    records = {}
    required = ('protective_earth_record', 'independent_link_loss_stop_record')
    if require_mount or loaded_speed_ramp:
        required += ('base_mount_record',)
    if require_unloaded:
        required += ('motor_unloaded_record',)
    for key in required:
        name = commissioning.get(key)
        if not isinstance(name, str) or not name.strip():
            raise RuntimeError(f'Missing verified commissioning record: {key}')
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT / 'experiments') or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f'Invalid commissioning record: {key}')
        records[key] = str(path)
    return records


def inspect(drive):
    if drive.read(71, 3) != [1, 96, 0]:
        raise RuntimeError('Unexpected communication fingerprint')
    return {'parameters': {a: drive.read(a)[0] for a in (*BASELINE, 6)},
            'monitor': drive.monitor()}


def run_campaign(drive, log, report, comparison=None, reference=5, settling_diagnostic=False, smoothing_ms=None):
    initial = inspect(drive)
    report['initial'] = initial
    parameters = initial['parameters']
    expected = {**BASELINE, **(comparison or {})}
    if any(parameters[a] != value for a, value in expected.items()) or parameters[6] not in (150, 300, 450):
        raise RuntimeError('Expected verified P100S tuning and stopped source1 configuration')
    require_still(initial['monitor'])
    if initial['monitor']['mode'] != 1 or initial['monitor']['outputs'] != 18:
        raise RuntimeError('Expected disabled speed mode and idle output state')

    short_trials = SHORT_TRIALS[:2] if settling_diagnostic else SHORT_TRIALS
    for signed_five, seconds in (*short_trials, *SUSTAINED_TRIALS):
        rpm = reference if signed_five > 0 else -reference
        if commissioning_records(require_mount=True) != report['commissioning_records']:
            raise RuntimeError('Commissioning records changed')
        current = inspect(drive)
        if current['parameters'] != parameters or current['monitor']['outputs'] != 18:
            raise RuntimeError('Drive no longer matches the stopped campaign baseline')
        require_still(current['monitor'])
        result = run(drive, log, execute=True, restore_target=RESTORE, seconds=seconds,
                     rpm=rpm, keep_speed_limit=True, diagnostic_four_seconds=seconds == 4,
                     diagnostic_sustained=seconds == 8, smoothing_ms=smoothing_ms)
        minimum_tracking = (.2 if settling_diagnostic else 2) if seconds == 4 else 5
        assessment = evaluate(result.get('motion_samples', []), result, minimum_tracking_s=minimum_tracking)
        assessment['minimum_tracking_s'] = minimum_tracking
        assessment['torque_filter_percent'] = parameters[7]
        report['trials'].append({'result': result, 'assessment': assessment})
        log.event('stability_trial_assessment', **assessment)
        if log.error or not assessment['passed']:
            report['status'] = 'campaign_stopped_after_failed_trial'
            if not log.error and result.get('motion_trigger_attempted'):
                record_overspeed_recovery(drive, log, result)
            return

    report['final'] = inspect(drive)
    require_still(report['final']['monitor'])
    if log.error or report['final']['parameters'] != parameters or report['final']['monitor']['outputs'] != 18:
        raise RuntimeError('Campaign final disabled-state readback mismatch')
    report['status'] = 'settling_diagnostic_completed' if settling_diagnostic else 'motor_feedback_campaign_passed'


def compare_filter(drive, log, report):
    compare_profile(drive, log, report, {7: 80})


def compare_profile(drive, log, report, settings, reference=5, settling_diagnostic=False, smoothing_ms=None):
    initial = inspect(drive)
    if initial['parameters'] != {**BASELINE, 6: 150}:
        raise RuntimeError('Tuning comparison requires the exact PA5=300 and PA6=150 baseline')
    require_still(initial['monitor'])
    if initial['monitor']['mode'] != 1 or initial['monitor']['outputs'] != 18:
        raise RuntimeError('Tuning comparison requires disabled speed mode')
    report['before_comparison'] = initial
    report['comparison_settings'] = settings
    try:
        for address, value in settings.items():
            drive.write(address, value)
        run_campaign(drive, log, report, comparison=settings, reference=reference,
                     settling_diagnostic=settling_diagnostic, smoothing_ms=smoothing_ms)
    finally:
        try:
            report['comparison_stop'] = stop(drive, log)
            for address in reversed(settings):
                drive.write(address, initial['parameters'][address])
            report['after_comparison'] = inspect(drive)
            if report['after_comparison']['parameters'] != initial['parameters']:
                raise RuntimeError('Tuning comparison restoration readback mismatch')
        except Exception:
            report['status'] = 'comparison_stop_or_restore_unverified'
            raise


def main():
    import serial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM3')
    parser.add_argument('--execute', action='store_true')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare-torque-filter', action='store_true', help='Temporary PA7 100 to 80 percent comparison')
    comparison.add_argument('--compare-speed-gain', action='store_true', help='Temporary PA5=450 and PA6=450 comparison')
    comparison.add_argument('--compare-four-rpm', action='store_true', help='Repeat the PA5=450/PA6=450 profile at 4 RPM')
    comparison.add_argument('--diagnose-four-rpm-settling', action='store_true',
                            help='At 4 RPM, verify safe short trials before a separate 8-second settling diagnostic')
    comparison.add_argument('--compare-startup-curve', action='store_true', help='Compare temporary PA42=500 ms')
    parser.add_argument('--curve-integral-ms', type=int, choices=(300, 450), help='PA6 for the startup curve comparison (default 450)')
    parser.add_argument('--curve-settling-diagnostic', action='store_true', help='Check both short starts before a separate settling diagnostic')
    parser.add_argument('--curve-five-rpm', action='store_true', help='Use 5 RPM with the 300 ms integration curve comparison')
    args = parser.parse_args()
    if (args.curve_integral_ms is not None or args.curve_settling_diagnostic or args.curve_five_rpm) and not args.compare_startup_curve:
        parser.error('Curve options require --compare-startup-curve')
    if args.curve_five_rpm and args.curve_integral_ms != 300:
        parser.error('--curve-five-rpm requires --curve-integral-ms 300')
    if any((args.compare_torque_filter, args.compare_speed_gain, args.compare_four_rpm,
            args.diagnose_four_rpm_settling, args.compare_startup_curve)) and not args.execute:
        parser.error('Tuning comparison requires --execute')
    root = ROOT / 'results' / 'turntable_stability'
    root.mkdir(parents=True, exist_ok=True)
    key = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8] + '_campaign'
    log = Journal(root / (key + '.jsonl'))
    report = {'port': args.port, 'execute_requested': args.execute, 'trials': [], 'status': 'failed'}
    try:
        try:
            report['commissioning_records'] = commissioning_records(require_mount=args.execute)
        except RuntimeError as exc:
            report['commissioning_issue'] = str(exc)
            if args.execute:
                report['status'] = 'powered_test_locked'
                raise
        with serial.Serial(args.port, 9600, bytesize=8, parity='N', stopbits=2,
                           timeout=.01, write_timeout=.3) as port:
            if args.compare_torque_filter:
                compare_filter(ComparisonDrive(port, log), log, report)
            elif args.compare_startup_curve:
                compare_profile(ComparisonDrive(port, log), log, report, {6: args.curve_integral_ms or 450, 5: 450},
                                reference=5 if args.curve_five_rpm else 4, smoothing_ms=500,
                                settling_diagnostic=args.curve_settling_diagnostic)
            elif args.compare_speed_gain or args.compare_four_rpm or args.diagnose_four_rpm_settling:
                compare_profile(ComparisonDrive(port, log), log, report, {6: 450, 5: 450},
                                reference=4 if args.compare_four_rpm or args.diagnose_four_rpm_settling else 5,
                                settling_diagnostic=args.diagnose_four_rpm_settling)
            elif args.execute:
                run_campaign(InternalDrive(port, log), log, report)
            else:
                report['initial'] = inspect(ReadOnlyDrive(port, log))
                report['status'] = 'inspection_complete'
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        log.close()
        path = root / (key + '.json')
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps({'status': report['status'], 'error': report.get('error'),
                      'commissioning_issue': report.get('commissioning_issue'), 'report': str(path)}))
    return 0 if report['status'] in ('inspection_complete', 'motor_feedback_campaign_passed',
                                    'settling_diagnostic_completed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
