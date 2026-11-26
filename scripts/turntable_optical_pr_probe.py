"""Capture a fixed-base optical baseline or a bounded Pr or speed comparison."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

import cv2
import numpy as np

from hikrobot_capture import DEFAULT_IMPORT, TriggerCamera, check, enumerate_devices, load_sdk, save_frame
from measure_turntable_rim import assess_steady_rim, patch, shift
from p100s_jog import Journal
from p100s_alarm_recovery import record_overspeed_recovery
from p100s_internal_speed import InternalDrive
from p100s_loaded_speed_ramp import check_loaded_speed_ramp
from p100s_pr_stage import (FinitePrDrive, PR_SPEED, SMALL_STEP_PULSES, SHORTER_STEP_PULSES, EXPANDED_STEP_PULSES, WIDE_STEP_PULSES, SHORT_STEP_OPTIONS,
                            BASE_POSITION_FILTER, POSITION_FILTER, POSITION_FILTER_TYPE, TEST_POSITION_FILTER,
                            LOW_FILTERED_POSITION_GAIN, LOW_FILTERED_SPEED_GAIN,
                            check_finite_step, inspect, require_configuration)
from p100s_stability_campaign import ComparisonDrive, ROOT, commissioning_records


TORQUE_LIMITS = {34: 14, 35: 65522}
EXPANDED_PR_TORQUE_LIMITS = {34: 15, 35: 65521}
FRAME_LIMIT = 120
REFERENCE_LIMIT_PX = .20
REFERENCE_HARD_LIMIT_PX = .30
REFERENCE_CONFIRM_NS = 50_000_000


def check_optical_reference(row, exceeded_since_ns):
    disagreement = row['reference_disagreement_px']
    if not (0 <= disagreement < REFERENCE_HARD_LIMIT_PX and all(score >= .95 for score in row['scores'])):
        raise RuntimeError('Optical reference shifted sharply or lost its match')
    if disagreement <= REFERENCE_LIMIT_PX:
        return None
    now_ns = row['trigger_monotonic_ns']
    if exceeded_since_ns is None:
        return now_ns
    if now_ns - exceeded_since_ns >= REFERENCE_CONFIRM_NS:
        raise RuntimeError('Optical reference disagreement persisted for at least 50 ms')
    return exceeded_since_ns


@contextmanager
def cancel_before_camera_close(cancelled):
    try:
        yield
    except BaseException:
        cancelled.set()
        raise


def probe(args, report, motion, log, frames):
    import serial

    cancelled = threading.Event()
    finished = threading.Event()
    worker = None
    ramp = getattr(args, 'loaded_speed_ramp', False)
    slower_integral = getattr(args, 'slower_speed_integral', False)
    direct_reference_rpm = 3 if getattr(args, 'direct_three_rpm', False) else 4
    if getattr(args, 'direct_five_rpm', False):
        direct_reference_rpm = 5
    direct_four = getattr(args, 'direct_four_rpm', False) or direct_reference_rpm != 4
    torque_cap = getattr(args, 'speed_torque_cap', 14)
    lower_torque_bandwidth = getattr(args, 'lower_torque_bandwidth', False)
    terminal_jog = getattr(args, 'terminal_jog', False)
    terminal_integral_ms = getattr(args, 'terminal_integral_ms', 300)
    small_pr_step = getattr(args, 'small_pr_step', False)
    small_pr_pulses = getattr(args, 'small_pr_pulses', SMALL_STEP_PULSES)
    position_gain = 40 if getattr(args, 'small_pr_position_gain_40', False) else 80
    if getattr(args, 'small_pr_position_gain_20', False):
        position_gain = LOW_FILTERED_POSITION_GAIN
    pr_integral_ms = 300 if getattr(args, 'small_pr_integral_300', False) else 150
    if getattr(args, 'small_pr_integral_450', False):
        pr_integral_ms = 450
    pr_speed = 3 if getattr(args, 'small_pr_speed_3', False) else 4
    higher_pr_cap = getattr(args, 'small_pr_torque_cap_15', False)
    compare_position_filter = getattr(args, 'small_pr_position_filter_1000', False)
    speed_gain = LOW_FILTERED_SPEED_GAIN if getattr(args, 'small_pr_speed_gain_150', False) else 300
    pr_torque_limits = EXPANDED_PR_TORQUE_LIMITS if higher_pr_cap else TORQUE_LIMITS
    capture_window = getattr(args, 'capture_window', None)
    rois = [args.rim, args.base, args.desk]
    if capture_window is not None:
        x, y, width, height = capture_window
        if min(x, y) < 0 or min(width, height) < 16:
            raise ValueError('Invalid camera acquisition window')
        rois = [(rx - x, ry - y, rw, rh) for rx, ry, rw, rh in rois]
        if any(rx < 0 or ry < 0 or rx + rw > width or ry + rh > height for rx, ry, rw, rh in rois):
            raise ValueError('Camera acquisition window must include rim, base and desk ROIs')

    def trial():
        try:
            if commissioning_records(require_mount=True, require_unloaded=args.unloaded,
                                     loaded_speed_ramp=ramp, slower_integral=slower_integral,
                                     direct_four=direct_four, torque_cap=torque_cap,
                                     terminal_jog=terminal_jog, small_pr_step=small_pr_step) != report['commissioning_records']:
                raise RuntimeError('Site records changed during preflight')
            motion['status'] = 'failed'
            with serial.Serial(args.port, 9600, bytesize=8, parity='N', stopbits=2,
                               timeout=.01, write_timeout=.3) as port:
                direction = 1 if args.direction == 'forward' else -1
                if ramp:
                    drive_type = ComparisonDrive if terminal_integral_ms == 450 else InternalDrive
                    check_loaded_speed_ramp(drive_type(port, log), log, motion, direction, cancelled,
                                            faster_feedback=args.faster_speed_feedback, slower_integral=slower_integral,
                                            direct_four=direct_four, torque_cap=torque_cap,
                                            lower_torque_bandwidth=lower_torque_bandwidth,
                                            direct_reference_rpm=direct_reference_rpm, terminal_jog=terminal_jog,
                                            lower_speed_gain=args.lower_speed_gain,
                                            terminal_integral_ms=terminal_integral_ms)
                    return
                drive = FinitePrDrive(port, log)
                if {a: drive.read(a)[0] for a in TORQUE_LIMITS} != TORQUE_LIMITS:
                    raise RuntimeError('Expected existing 14 percent torque limits')
                if position_gain != 80:
                    require_configuration(inspect(drive), staged=True)
                if compare_position_filter and (drive.read(POSITION_FILTER)[0] != BASE_POSITION_FILTER
                                                or drive.read(POSITION_FILTER_TYPE)[0] != 0):
                    raise RuntimeError('Expected the original position filter settings')
                try:
                    if position_gain != 80:
                        if cancelled.is_set() or log.error:
                            raise RuntimeError('Optical preflight was cancelled before gain adjustment')
                        if position_gain == 40:
                            drive.write(9, position_gain)
                        if pr_integral_ms != 150:
                            drive.write(6, pr_integral_ms)
                        if pr_speed != 4:
                            drive.write(PR_SPEED, pr_speed)
                        if higher_pr_cap:
                            for address, value in pr_torque_limits.items():
                                drive.write(address, value)
                        if compare_position_filter:
                            drive.write(POSITION_FILTER, TEST_POSITION_FILTER)
                        if position_gain == LOW_FILTERED_POSITION_GAIN:
                            drive.write(9, position_gain)
                        if speed_gain != 300:
                            drive.write(5, speed_gain)
                    motion['position_gain'] = position_gain
                    motion['torque_limit_words'] = pr_torque_limits
                    check_finite_step(drive, log, motion, direction,
                                      torque_limits=pr_torque_limits, cancel_event=cancelled, small_step=small_pr_step,
                                      position_gain=motion['position_gain'], small_step_pulses=small_pr_pulses,
                                      pr_speed=pr_speed, speed_integral_ms=pr_integral_ms,
                                      compare_position_filter=compare_position_filter, speed_gain=speed_gain,
                                      index_target=getattr(args, 'pr_index_target', None),
                                      expected_origin=getattr(args, 'pr_expected_origin', None))
                finally:
                    if motion.get('after', {}).get('monitor', {}).get('alarm') == 1:
                        record_overspeed_recovery(drive, log, motion)
                    if position_gain != 80:
                        stopped = inspect(drive)
                        gain = stopped['pa'][9]
                        integral = stopped['pa'][6]
                        stopped_speed_gain = stopped['pa'][5]
                        stopped_speed = stopped['pr'][4]
                        if gain not in (position_gain, 80) or integral not in (150, pr_integral_ms) or stopped_speed not in (4, pr_speed):
                            raise RuntimeError('Unknown loop settings during restoration')
                        if stopped_speed_gain not in (300, speed_gain):
                            raise RuntimeError('Unknown speed gain during restoration')
                        require_configuration(stopped, staged=True, position_gain=gain,
                                              pr_speed=stopped_speed, speed_integral_ms=integral, speed_gain=stopped_speed_gain)
                        if speed_gain != 300:
                            if stopped_speed_gain != 300:
                                drive.write(5, 300)
                            motion['restored_speed_gain'] = drive.read(5)[0]
                            if motion['restored_speed_gain'] != 300:
                                raise RuntimeError('Could not verify original speed gain')
                        if compare_position_filter:
                            current_filter = drive.read(POSITION_FILTER)[0]
                            if current_filter == TEST_POSITION_FILTER:
                                drive.write(POSITION_FILTER, BASE_POSITION_FILTER)
                            motion['restored_position_filter_word'] = drive.read(POSITION_FILTER)[0]
                            if motion['restored_position_filter_word'] != BASE_POSITION_FILTER:
                                raise RuntimeError('Could not verify original position filter')
                        if stopped_speed != 4:
                            drive.write(PR_SPEED, 4)
                            motion['restored_pr_speed_rpm'] = drive.read(PR_SPEED)[0]
                        if higher_pr_cap:
                            for address, value in TORQUE_LIMITS.items():
                                if drive.read(address)[0] != value:
                                    drive.write(address, value)
                            motion['restored_torque_limit_words'] = {a: drive.read(a)[0] for a in TORQUE_LIMITS}
                            if motion['restored_torque_limit_words'] != TORQUE_LIMITS:
                                raise RuntimeError('Could not verify original torque limits')
                        if integral != 150:
                            drive.write(6, 150)
                        if gain != 80:
                            drive.write(9, 80)
                        motion['restored_position_gain'] = drive.read(9)[0]
                        motion['restored_speed_integral_ms'] = drive.read(6)[0]
        except BaseException as exc:
            motion['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            finished.set()

    sdk = load_sdk(DEFAULT_IMPORT)
    initialize = getattr(sdk.MvCamera, 'MV_CC_Initialize', None)
    finalize = getattr(sdk.MvCamera, 'MV_CC_Finalize', None)
    initialized = False
    try:
        if initialize:
            check(initialize(), 'Initialize')
            initialized = True
        devices, descriptions = enumerate_devices(sdk, 'gige')
        matches = [device for device in descriptions if device['serial'] == args.serial]
        if len(matches) != 1:
            raise RuntimeError('Expected exactly one camera with the selected serial')

        reference = None
        exceeded_since_ns = None
        post_frames = 0
        camera_options = {'capture_window': capture_window} if capture_window is not None else {}
        with TriggerCamera(sdk, devices, matches[0]['index'], args.exposure_us, args.gain_db, **camera_options) as camera, cancel_before_camera_close(cancelled):
            frame_limit = 1400 if capture_window is not None else 180 if ramp else FRAME_LIMIT
            first_trigger = finished_at = None
            for index in range(frame_limit if args.execute else 12):
                pixels, metadata = camera.capture(1000)
                metadata.update(camera=matches[0], capture_index=index)
                trigger_ns = metadata['trigger_monotonic_ns']
                if first_trigger is None:
                    first_trigger = trigger_ns
                if capture_window is not None and trigger_ns - first_trigger > 23_000_000_000:
                    raise RuntimeError('Cropped acquisition reached the trial time limit')
                if (capture_window is not None and (not args.execute or index % 4 == 0)
                        or capture_window is None and (not ramp or index % 2 == 0)):
                    frames.append((pixels, metadata))
                image = np.frombuffer(pixels, np.uint8).reshape(metadata['height'], metadata['width'])
                current = []
                matches_for_frame = []
                for region_index, (region, roi) in enumerate(zip(('rim', 'base', 'desk'), rois)):
                    try:
                        region_patch = patch(image, roi)
                        previous = region_patch if reference is None else reference[region_index]
                        matches_for_frame.append(shift(previous, region_patch))
                        current.append(region_patch)
                    except (ValueError, RuntimeError, cv2.error) as exc:
                        metadata['optical_failure_region'] = region
                        if not frames or frames[-1][1] is not metadata:
                            frames.append((pixels, metadata))
                        report['optical_failure_frame'] = {'capture_index': index, 'region': region, 'error': str(exc)}
                        raise RuntimeError(f'Optical {region} tracking failed: {exc}') from exc
                if reference is None:
                    reference = current
                rim, base, desk = matches_for_frame
                disagreement = float(np.linalg.norm(np.subtract(base[0], desk[0])))
                row = {'trigger_monotonic_ns': metadata['trigger_monotonic_ns'], 'rim_shift_px': rim[0],
                       'base_shift_px': base[0], 'desk_shift_px': desk[0], 'reference_disagreement_px': disagreement,
                       'scores': [rim[1], base[1], desk[1]]}
                report['optical'].append(row)
                exceeded_since_ns = check_optical_reference(row, exceeded_since_ns)
                rim_relative = float(np.linalg.norm(np.subtract(rim[0], base[0])))
                if (args.unloaded or (worker is None and exceeded_since_ns is None)) and rim_relative > .2:
                    raise RuntimeError('Table moved during the unloaded check' if args.unloaded and worker is not None
                                       else 'Table moved during the stationary baseline')
                preflight_ready = (index >= 7 and exceeded_since_ns is None
                                   and (capture_window is None or trigger_ns - first_trigger >= 700_000_000))
                if args.execute and worker is None and preflight_ready:
                    worker = threading.Thread(target=trial, name='bounded-turntable-probe')
                    worker.start()
                if finished.is_set():
                    if finished_at is None:
                        finished_at = trigger_ns
                    post_frames += 1
                    if post_frames >= 6 and (capture_window is None or trigger_ns - finished_at >= 600_000_000):
                        break
            post_ready = post_frames >= 6 and (capture_window is None or trigger_ns - finished_at >= 600_000_000)
            if args.execute and not post_ready:
                raise RuntimeError('Capture budget ended before the post-stop optical window')
        report['status'] = 'capture_complete' if args.execute else 'stationary_optical_baseline_complete'
    finally:
        cancelled.set()
        if worker is not None:
            worker.join()
        if initialized and finalize:
            check(finalize(), 'Finalize')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--rim', nargs=4, type=int, required=True)
    parser.add_argument('--base', nargs=4, type=int, required=True)
    parser.add_argument('--desk', nargs=4, type=int, required=True)
    parser.add_argument('--capture-window', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'),
                        help='Optional acquisition window in sensor pixels enclosing all three ROIs')
    parser.add_argument('--exposure-us', type=float, default=8000)
    parser.add_argument('--gain-db', type=float, default=0)
    parser.add_argument('--port', default='COM3')
    parser.add_argument('--direction', choices=('forward', 'reverse'), default='forward')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--unloaded', action='store_true', help='Require a documented decoupled and secured motor; table must stay stationary')
    parser.add_argument('--loaded-speed-ramp', action='store_true', help='Run the bounded coupled speed-mode diagnostic')
    parser.add_argument('--small-pr-step', action='store_true', help='Run one short position diagnostic')
    parser.add_argument('--small-pr-pulses', type=int, choices=SHORT_STEP_OPTIONS,
                        default=SMALL_STEP_PULSES)
    pr_gain = parser.add_mutually_exclusive_group()
    pr_gain.add_argument('--small-pr-position-gain-40', action='store_true', help='Compare PA9=40 for the short Pr step')
    pr_gain.add_argument('--small-pr-position-gain-20', action='store_true', help='Compare PA9=20 on the filtered short Pr step')
    pr_integral = parser.add_mutually_exclusive_group()
    pr_integral.add_argument('--small-pr-integral-300', action='store_true', help='Compare PA6=300 ms for a short Pr step')
    pr_integral.add_argument('--small-pr-integral-450', action='store_true', help='Compare PA6=450 ms for the 192- or 1024-pulse step')
    parser.add_argument('--small-pr-speed-3', action='store_true', help='Compare 3 RPM for the 1024-pulse step')
    parser.add_argument('--small-pr-torque-cap-15', action='store_true', help='Compare 15 percent torque for the 512-pulse step')
    parser.add_argument('--small-pr-position-filter-1000', action='store_true',
                        help='Compare PA19=1000 on a guarded short step')
    parser.add_argument('--small-pr-speed-gain-150', action='store_true',
                        help='Compare PA5=150 on the filtered short Pr step')
    pr_index = parser.add_mutually_exclusive_group()
    pr_index.add_argument('--pr-index-target', type=int, help='Position for one bounded approach, in full encoder counts')
    pr_index.add_argument('--pr-expected-origin', type=int, help='Require the indexed start before the reverse test')
    comparison = parser.add_mutually_exclusive_group()
    parser.add_argument('--faster-speed-feedback', action='store_true', help='Compare temporary PA8=125 percent')
    comparison.add_argument('--slower-speed-integral', action='store_true', help='Compare temporary PA6=300 ms')
    comparison.add_argument('--direct-four-rpm', action='store_true', help='Compare 4 RPM with the bounded torque profile')
    comparison.add_argument('--direct-three-rpm', action='store_true', help='Compare 3 RPM with the lower torque bandwidth')
    comparison.add_argument('--direct-five-rpm', action='store_true', help='Compare 5 RPM under the 6 RPM speed protection')
    parser.add_argument('--speed-torque-cap', type=int, choices=(14, 15), default=14)
    parser.add_argument('--lower-torque-bandwidth', action='store_true', help='Compare temporary PA7=80 percent')
    parser.add_argument('--terminal-jog', action='store_true', help='Use the bounded terminal JOG input')
    parser.add_argument('--lower-speed-gain', action='store_true', help='Compare PA5=300 on bounded terminal JOG')
    parser.add_argument('--terminal-integral-ms', type=int, choices=(300, 450), default=300)
    args = parser.parse_args()
    direct_trial = args.direct_four_rpm or args.direct_three_rpm or args.direct_five_rpm
    if args.capture_window is not None:
        args.capture_window = tuple(args.capture_window)
    if args.unloaded and not args.execute:
        parser.error('--unloaded requires --execute')
    if args.loaded_speed_ramp and (not args.execute or args.unloaded):
        parser.error('--loaded-speed-ramp requires --execute with the transmission coupled')
    if args.small_pr_step and (not args.execute or args.unloaded or args.loaded_speed_ramp or args.capture_window is None):
        parser.error('--small-pr-step requires --execute, a validated capture window and the coupled position-mode path')
    lower_pr_gain = args.small_pr_position_gain_40 or args.small_pr_position_gain_20
    if lower_pr_gain and not args.small_pr_step:
        parser.error('A lower position gain requires --small-pr-step')
    if args.small_pr_position_gain_20 and not args.small_pr_position_filter_1000:
        parser.error('--small-pr-position-gain-20 requires --small-pr-position-filter-1000')
    if args.small_pr_speed_gain_150 and (not args.small_pr_position_filter_1000 or not args.small_pr_position_gain_40):
        parser.error('--small-pr-speed-gain-150 requires the filtered step with PA9=40')
    if args.small_pr_pulses != SMALL_STEP_PULSES and not args.small_pr_position_gain_40:
        parser.error('Nondefault short displacement requires --small-pr-position-gain-40')
    longer_pr_integral = args.small_pr_integral_300 or args.small_pr_integral_450
    if args.small_pr_pulses >= EXPANDED_STEP_PULSES and not longer_pr_integral:
        parser.error('Expanded short steps require a longer speed integral')
    if longer_pr_integral and not lower_pr_gain:
        parser.error('Longer Pr integrals require a lower position gain')
    if args.small_pr_integral_450 and (args.small_pr_pulses not in (SHORTER_STEP_PULSES, WIDE_STEP_PULSES) or args.small_pr_speed_3):
        parser.error('--small-pr-integral-450 requires the 192- or 1024-pulse comparison at 4 RPM')
    if args.small_pr_speed_3 and args.small_pr_pulses != WIDE_STEP_PULSES:
        parser.error('--small-pr-speed-3 requires the 1024-pulse comparison')
    if args.small_pr_torque_cap_15 and args.small_pr_pulses != EXPANDED_STEP_PULSES:
        parser.error('--small-pr-torque-cap-15 requires the 512-pulse comparison')
    filtered_short = (args.small_pr_pulses == SHORTER_STEP_PULSES and args.direction == 'reverse'
                      and args.small_pr_position_gain_40 and not args.small_pr_speed_gain_150)
    if args.pr_index_target is not None or args.pr_expected_origin is not None:
        if (not args.small_pr_step or not args.small_pr_position_filter_1000 or not args.small_pr_position_gain_40
                or not args.small_pr_integral_300 or args.small_pr_speed_gain_150
                or args.small_pr_speed_3 or args.small_pr_torque_cap_15
                or (args.pr_expected_origin is not None and not filtered_short)
                or (args.pr_index_target is not None and args.small_pr_pulses != SMALL_STEP_PULSES)):
            parser.error('Indexing requires the filtered PA9=40/PA6=300 diagnostic, with reverse 192 pulses for the test')
    if args.small_pr_position_filter_1000 and (not lower_pr_gain or not args.small_pr_integral_300
            or not (args.small_pr_pulses == SMALL_STEP_PULSES or filtered_short)
            or args.small_pr_speed_3 or args.small_pr_torque_cap_15):
        parser.error('--small-pr-position-filter-1000 requires a supported short step with lower position gain and PA6=300')
    if (args.faster_speed_feedback or args.slower_speed_integral or direct_trial) and not args.loaded_speed_ramp:
        parser.error('Speed comparisons require --loaded-speed-ramp')
    if (args.faster_speed_feedback and (args.slower_speed_integral or direct_trial)
            and not (args.direct_three_rpm and args.terminal_jog and args.lower_speed_gain
                     and args.direction == 'reverse' and args.speed_torque_cap == 14)):
        parser.error('Faster feedback with a direct comparison requires reverse terminal JOG at 3 RPM and the 14 percent cap')
    if direct_trial and args.capture_window is None:
        parser.error('Direct speed comparison requires a validated camera acquisition window')
    if args.speed_torque_cap != 14 and not direct_trial:
        parser.error('--speed-torque-cap 15 requires a direct speed comparison')
    if args.lower_torque_bandwidth and (not direct_trial or (args.speed_torque_cap == 15 and not (args.direct_three_rpm or args.terminal_jog))):
        parser.error('--lower-torque-bandwidth requires a direct comparison and permits 15 percent only at 3 RPM or with terminal JOG')
    if args.direct_three_rpm and not args.lower_torque_bandwidth:
        parser.error('--direct-three-rpm requires --lower-torque-bandwidth')
    if args.direct_five_rpm and (not args.lower_torque_bandwidth or args.speed_torque_cap != 14):
        parser.error('--direct-five-rpm requires --lower-torque-bandwidth and the 14 percent cap')
    if args.terminal_jog and not (args.direct_four_rpm or (args.direct_three_rpm and args.lower_speed_gain)):
        parser.error('--terminal-jog requires --direct-four-rpm or --direct-three-rpm with --lower-speed-gain')
    if (args.terminal_jog and args.direct_four_rpm and args.speed_torque_cap == 15
            and (args.direction != 'reverse' or not args.lower_torque_bandwidth)):
        parser.error('4 RPM terminal JOG at the 15 percent cap requires reverse direction and --lower-torque-bandwidth')
    if args.lower_speed_gain and (not args.terminal_jog or not args.lower_torque_bandwidth):
        parser.error('--lower-speed-gain requires terminal JOG and --lower-torque-bandwidth')
    if (args.lower_speed_gain and args.direction == 'reverse'
            and (not args.direct_three_rpm or args.speed_torque_cap != 14)):
        parser.error('Reverse terminal JOG with --lower-speed-gain requires --direct-three-rpm and the 14 percent cap')
    if args.terminal_integral_ms == 450 and not (args.lower_speed_gain and args.direct_four_rpm):
        parser.error('--terminal-integral-ms 450 requires --lower-speed-gain and --direct-four-rpm')
    report = {'status': 'failed', 'optical': [], 'saved_count': 0, 'execute_requested': args.execute,
              'rim_roi': args.rim, 'base_roi': args.base, 'desk_roi': args.desk, 'unloaded_requested': args.unloaded,
              'loaded_speed_ramp': args.loaded_speed_ramp}
    report['capture_window'] = args.capture_window
    if args.execute:
        try:
            report['commissioning_records'] = commissioning_records(require_mount=True, require_unloaded=args.unloaded,
                                                                    loaded_speed_ramp=args.loaded_speed_ramp,
                                                                    slower_integral=args.slower_speed_integral,
                                                                    direct_four=direct_trial,
                                                                    torque_cap=args.speed_torque_cap,
                                                                    terminal_jog=args.terminal_jog,
                                                                    small_pr_step=args.small_pr_step)
        except (RuntimeError, OSError, ValueError) as exc:
            print(json.dumps({'status': 'powered_test_locked', 'error': str(exc)}))
            return 1
    kind = '_optical_speed_ramp' if args.loaded_speed_ramp else '_optical_pr_probe'
    key = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8] + kind
    root = ROOT / 'results' / 'turntable_stability'
    session = ROOT / 'captures' / 'turntable_optical_probe' / key
    root.mkdir(parents=True, exist_ok=True)
    session.mkdir(parents=True, exist_ok=False)
    motion = {'status': 'not_started', 'enable_sent': False, 'trigger_sent': False}
    frames = []
    log = Journal(root / (key + '.jsonl'))
    try:
        probe(args, report, motion, log, frames)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        log.close()
        path = root / (key + '.json')
        report.update(motion=motion, capture_session=str(session))
        if direct_trial:
            commands = motion.get('commands')
            command_s = commands[0]['monotonic'] if commands else 0
            direction = -1 if args.direction == 'forward' else 1
            report['steady_rim'] = assess_steady_rim(report['optical'], command_s,
                                                   motion.get('tracking_interval_monotonic'), direction)
        try:
            for index, (pixels, metadata) in enumerate(frames):
                save_frame(pixels, metadata, session / f'frame_{index:05d}.png')
                report['saved_count'] += 1
        except Exception as exc:
            report.update(status='failed', save_error=str(exc))
        finally:
            with path.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2)
    print(json.dumps({'status': report['status'], 'motion_status': motion['status'], 'report': str(path),
                      'error': report.get('error') or motion.get('error')}))
    expected = ('speed_ramp_motor_tracking_verified' if args.loaded_speed_ramp
                else 'finite_displacement_verified_in_motor_feedback')
    return int(report['status'] == 'failed' or (args.execute and (motion['status'] != expected or 'error' in motion))
               or (direct_trial and not report['steady_rim']['passed']))


if __name__ == '__main__':
    raise SystemExit(main())
