"""Experimental bounded moving-image trial; normal entry stays within 5 s.

The existing verified motor primitive owns COM3. A separate camera process
buffers images, so SDK waits and PNG writes cannot block the motor stop loop.
Host timing windows are retained; exposure-synchronous angles are NOT claimed.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from contextlib import ExitStack

from scanner_app.core import ROOT, run_id, utc_now


FROZEN = {
    'intrinsics': ('results/calibration/20261114_171540_4bca8bcc_current_intrinsics_final/20261114_171552_cd47c893/intrinsics.json', '318dd2cfa13e36d901ad414c5b7937ef2adee53816f1be026cf0d1c29254178d'),
    'laser': ('results/calibration/20261114_173326_15d65164_laser_solve/report.json', '50c854a038a9139d1fc8b3cc371f286e136103453be4bb56e7aa233b696d28fb'),
    'axis': ('results/calibration/20261114_174143_46480153_observed_axis_solve/axis.json', 'b9217e0e0b745fc0f31703a9122295bd175d4279313fd0d9a769d4a3a11e987b'),
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def frozen_inputs():
    result = {}
    for name, (relative, expected) in FROZEN.items():
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Frozen calibration changed: ' + name)
        result[name] = {'path': str(path), 'sha256': actual}
    return result


def camera_worker(directory, ready, start, stop_capture, stopped, done,
                  cancel, heartbeat, synchronized=False):
    from hikrobot_capture import (DEFAULT_IMPORT, TriggerCamera, check,
                                  enumerate_devices, load_sdk, save_frame)
    directory = Path(directory)
    report = {'status': 'starting', 'frames': [], 'errors': []}
    buffered = []
    sdk = None
    initialized = False
    clock = None
    try:
        sdk = load_sdk(DEFAULT_IMPORT)
        initialize = getattr(sdk.MvCamera, 'MV_CC_Initialize', None)
        if initialize:
            check(initialize(), 'Initialize')
            initialized = True
        devices, descriptions = enumerate_devices(sdk, 'gige')
        matches = [d for d in descriptions if d['serial'] == 'DB3020797']
        if len(matches) != 1:
            raise RuntimeError('Expected one calibrated camera')
        report['camera'] = matches[0]
        # Single owner, full sensor, sequential software triggers; experimental
        # moving use is confined to this file, not the stopped-scan application.
        with ExitStack() as resources:
            camera = resources.enter_context(TriggerCamera(sdk, devices, matches[0]['index'], 8000, 0))
            window = camera.acquisition_window
            if (not window or window['offset_px'] != [0, 0]
                    or window['size_px'] != [2448, 2048]
                    or window['max_size_px'] != [2448, 2048]
                    or camera.settings['ExposureTime'] != 8000
                    or camera.settings['Gain'] != 0):
                raise RuntimeError('Unexpected acquisition settings')
            if synchronized:
                from camera_exposure_clock import ExposureClock
                clock = ExposureClock(camera)
                resources.callback(clock.close)
                clock.open()

            def capture(phase):
                if clock:
                    clock.latch()
                pixels, meta = camera.capture(timeout_ms=1200)
                if clock:
                    clock.latch()
                heartbeat.value = time.perf_counter()
                meta.update(capture_phase=phase, camera=matches[0],
                            table_angle_deg=None,
                            timing_status='host trigger/receive bracket only; no exposure sync')
                buffered.append((pixels, meta))

            for _ in range(3):
                capture('before')
            ready.set()
            deadline = time.perf_counter() + 90
            while not start.wait(.05):
                if stop_capture.is_set() or cancel.is_set():
                    break
                if time.perf_counter() > deadline:
                    raise RuntimeError('Motion start handshake timed out')
            if start.is_set() and not stop_capture.is_set() and not cancel.is_set():
                while not stop_capture.is_set() and not cancel.is_set():
                    if len(buffered) >= 45:
                        raise RuntimeError('Bounded camera buffer exhausted')
                    capture('during_trial')
            if not done.wait(30):
                raise RuntimeError('Motor completion handshake timed out')
            if stopped.is_set():
                for _ in range(3):
                    capture('after_verified_stop')
            report['status'] = 'captured'
    except BaseException as exc:
        report['status'] = 'failed'
        report['errors'].append(repr(exc))
        cancel.set()
    finally:
        if clock is not None and hasattr(clock, 'frequency_hz'):
            write_json(directory / 'exposure_clock.json', clock.data())
        if sdk is not None and initialized:
            finalize = getattr(sdk.MvCamera, 'MV_CC_Finalize', None)
            if finalize:
                try:
                    check(finalize(), 'Finalize')
                except Exception as exc:
                    report['errors'].append(repr(exc))
                    report['status'] = 'failed'
                    cancel.set()
        # Disk work is outside the motion-capture phase and outside its process.
        write_json(directory / 'buffer_manifest.json', {
            'buffered_frames': len(buffered), 'status': report['status'],
            'metadata': [meta for _, meta in buffered], 'errors': report['errors']})
        for index, (pixels, meta) in enumerate(buffered):
            path = directory / f'frame_{index:04d}.png'
            try:
                save_frame(pixels, meta, path)
                report['frames'].append({'image': str(path), **meta})
                write_json(directory / 'save_progress.json', {
                    'saved_frames': len(report['frames']), 'buffered_frames': len(buffered)})
            except Exception as exc:
                report['errors'].append(repr(exc))
                report['status'] = 'failed'
                cancel.set()
        write_json(directory / 'camera_report.json', report)


def check_camera_health(process, heartbeat, started_at, now):
    if not process.is_alive():
        raise RuntimeError('Camera process exited during the trial')
    if started_at is not None and now - max(started_at, heartbeat.value) > .6:
        raise RuntimeError('Camera made no progress for 0.6 s; stop the trial')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--site-confirmation')
    parser.add_argument('--synchronized', action='store_true',
                        help='Record exposure events, camera clock latches, and narrow encoder queries')
    parser.add_argument('--direction', choices=('forward','reverse'), default='forward')
    parser.add_argument('--seconds', type=int, choices=(3,5), default=3)
    parser.add_argument('--streaming', action='store_true', help='Save lossless raw frames during motion')
    parser.add_argument('--revolution-validation',type=Path,
                        help='Separate full-circle experiment, gated by an independent short-run timing report')
    parser.add_argument('--ten-second-validation',type=Path,
                        help='Separately reviewed ten-second acceptance after a passed five-second streaming audit')
    args = parser.parse_args()
    if args.revolution_validation and args.ten_second_validation:
        parser.error('Ten-second acceptance and full-circle proposal are distinct modes')
    if args.seconds == 5 and not args.streaming:
        parser.error('Five-second capture requires streaming storage')
    if args.streaming:
        args.synchronized = True
    direction = 1 if args.direction == 'forward' else -1
    inputs = frozen_inputs()
    from p100s_factory_timed_trial import load_verified_trial, run_verified_trial
    profile = load_verified_trial(ROOT / 'configs/turntable_motion_guard.json')
    revolution_plan = None
    ten_second_plan = None
    if args.ten_second_validation:
        from p100s_ten_second_acceptance import prepare_ten_second_acceptance
        profile,ten_second_plan=prepare_ten_second_acceptance(args.ten_second_validation,args.site_confirmation)
        direction=-1;args.seconds=10;args.streaming=True;args.synchronized=True
    if args.revolution_validation:
        from p100s_continuous_revolution import prepare_revolution,require_long_motion_acceptance
        profile,revolution_plan=prepare_revolution(args.revolution_validation,args.site_confirmation)
        if args.execute:
            require_long_motion_acceptance()  # Before creating camera/serial owners.
        direction=revolution_plan['direction']
        args.synchronized=True
    if not args.execute:
        print(json.dumps({'status': 'offline_preflight_only', 'inputs': inputs,'revolution_plan':revolution_plan,'ten_second_plan':ten_second_plan,
                          'motion': (f'{direction*100:+d} motor rpm, encoder-predicted 360 degrees, <=120 seconds'
                                     if revolution_plan else f'{direction*100:+d} motor rpm for {args.seconds} seconds, one segment'),
                          'streaming': args.streaming}))
        return
    if not args.site_confirmation or not args.site_confirmation.strip():
        parser.error('Explicit current site confirmation required')
    import serial
    from p100s_internal_speed import InternalDrive
    from p100s_jog import Journal

    key = run_id()
    output = ROOT / 'results/scans' / (key + ('_cup_continuous_revolution' if revolution_plan else '_cup_continuous_trial'))
    directory = ROOT / 'captures/cup_continuous_trial' / key
    output.mkdir(parents=True)
    directory.mkdir(parents=True)
    report = {'status': 'started', 'started_utc': utc_now(), 'inputs': inputs,
              'site_confirmation': args.site_confirmation,
              'object': 'printed paper cup; transparent lid excluded from diffuse comparison',
              'requested_motor_rpm': direction * 100, 'requested_seconds': args.seconds,
              'streaming_storage': args.streaming,
              'scope': 'one short continuous-motion capture trial; no 360-degree acceptance',
              'capture_dir': str(directory), 'monitor_samples': [],
              'encoder_timing_samples': [], 'synchronized_capture_enabled': args.synchronized,
              'timing': 'QPC host brackets; camera exposure and drive register latch not synchronized'}
    write_json(output / 'protocol.json', report)
    if revolution_plan:
        report.update(revolution_plan=revolution_plan,requested_seconds=120,
                      scope='one continuous revolution; experimental encoder-predicted angle, maximum 362 degrees/120 seconds')
        write_json(output/'protocol.json',report)
    if ten_second_plan:
        report.update(ten_second_plan=ten_second_plan,
                      scope='one separately reviewed reverse ten-second acceptance run; maximum 18 motor revolutions')
        write_json(output/'protocol.json',report)
    print(output / 'report.json', flush=True)
    context = mp.get_context('spawn')
    ready, start, stop_capture, stopped, done, cancel = [context.Event() for _ in range(6)]
    heartbeat = context.Value('d', 0, lock=False)
    worker=camera_worker
    if revolution_plan or args.streaming:
        from cup_stream_camera import camera_stream_worker
        worker=camera_stream_worker
    worker_kwargs = {}
    if args.streaming and not revolution_plan:
        worker_kwargs['limits'] = {'max_frames': 140 if ten_second_plan else 80, 'max_capture_seconds': args.seconds+3,
                                   'required_free_bytes': 1024**3}
    process = context.Process(target=worker, args=(str(directory), ready,
        start, stop_capture, stopped, done, cancel, heartbeat, args.synchronized),
        kwargs=worker_kwargs,name='cup_camera')
    process.start()
    started_at = None
    last_progress = None

    class TimedDrive(InternalDrive):
        def monitor(self):
            before = time.perf_counter_ns()
            sample = super().monitor()
            sample.update(host_read_start_ns=before,
                          host_read_end_ns=time.perf_counter_ns(),
                          monitor_index=len(report['monitor_samples']))
            report['monitor_samples'].append(dict(sample))
            if args.synchronized:
                from encoder_qpc import read_timed_encoder
                report['encoder_timing_samples'].append(read_timed_encoder(self))
            return sample

    def on_sample(sample, phase):
        nonlocal started_at,last_progress
        report['monitor_samples'][sample['monitor_index']]['trial_phase'] = phase
        if phase == 'stopping':
            stop_capture.set()
            return
        if phase == 'moving' and started_at is None:
            started_at = time.perf_counter()
            start.set()
        check_camera_health(process, heartbeat, started_at, time.perf_counter())
        if revolution_plan and phase=='moving':
            now=time.perf_counter()
            if last_progress is None or now-last_progress>=10:
                print(json.dumps({'phase':'moving','encoder_predicted_degrees':
                    sample['encoder_offset']*revolution_plan['degrees_per_count'],
                    'elapsed_s':sample['elapsed_s']}),flush=True)
                last_progress=now

    journal = None
    try:
        deadline = time.perf_counter() + 25
        while not ready.wait(.05):
            if cancel.is_set() or not process.is_alive():
                raise RuntimeError('Camera preflight failed; no motor connection opened')
            if time.perf_counter() > deadline:
                raise RuntimeError('Camera preflight timed out; no motor connection opened')
        journal = Journal(output / 'serial.jsonl')
        with serial.Serial('COM3', 9600, bytesize=8, parity='N', stopbits=2,
                           timeout=.01, write_timeout=.3) as port:
            if args.synchronized:
                from encoder_qpc import TimedSerialPort
                port = TimedSerialPort(port)
            drive = TimedDrive(port, journal)
            if revolution_plan:
                from p100s_continuous_revolution import run_revolution
                report['motion']=run_revolution(drive,journal,profile,revolution_plan,cancel,on_sample)
            elif ten_second_plan:
                from p100s_ten_second_acceptance import run_ten_second_acceptance
                report['motion']=run_ten_second_acceptance(drive,journal,profile,ten_second_plan,cancel,on_sample)
            else:
                report['motion'] = run_verified_trial(drive, journal, profile,
                    direction=direction, seconds=args.seconds, cancel_event=cancel, on_sample=on_sample)
        motion = report['motion']
        if motion.get('cleanup_stop', {}).get('confirmed') and motion.get('restored_parameters'):
            stopped.set()
        if motion['status'] != 'motor_motion_and_stop_verified':
            raise RuntimeError(motion.get('error') or motion.get('cleanup_error') or motion['status'])
        report['status'] = ('revolution_complete_pending_reconstruction' if revolution_plan
                            else 'short_motion_complete_pending_image_timing_analysis')
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        cancel.set()
    finally:
        stop_capture.set()
        done.set()
        if journal:
            journal.close()
        write_json(output / 'report.json', report)
        # Full-resolution lossless PNG compression can take longer than capture.
        # The motor is already stopped; do not apply its live watchdog to saving.
        deadline = time.perf_counter() + 120
        while process.is_alive() and time.perf_counter() < deadline:
            process.join(1)
        if process.is_alive():
            # Camera-only process; the serial port has already been closed after
            # the verified primitive's mandatory stop/restore cleanup.
            process.terminate()
            process.join(3)
            report.update(status='failed', camera_error='Camera process exceeded 120 s after motor completion')
        camera_report = directory / 'camera_report.json'
        if camera_report.exists():
            camera_data = json.loads(camera_report.read_text(encoding='utf-8'))
            report['camera_report'] = str(camera_report)
            report['saved_frames'] = len(camera_data['frames'])
            if camera_data['status'] != 'captured':
                report.update(status='failed', camera_error=camera_data['errors'])
        else:
            report.update(status='failed', camera_error='Camera report missing')
        try:
            report['inputs_after'] = frozen_inputs()
        except Exception as exc:
            report.update(status='failed', input_error=str(exc))
        report['finished_utc'] = utc_now()
        write_json(output / 'report.json', report)
    print(json.dumps({k: report.get(k) for k in ('status', 'error', 'camera_error', 'saved_frames')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
