"""One guarded internal-speed test; YX manual PDF pp.67-68 (PA22=1, PA24).

The normal CLI path uses disabled internal-speed mode with factory drive limits.
The host still checks the measured speed and bounds the trial duration.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import time
import uuid

from p100s_jog import (DRIVE_LIMIT_PA, RtuDrive, Journal, crc16, factory_pa_defaults,
                       motion_lock_reason, require_still, signed16)

FACTORY_TRIAL_RPM = 100
FACTORY_TRIAL_SECONDS = .5
FACTORY_HOST_STOP_RPM = 120  # Margin over the +105 / -109 rpm recorded in panel JOG.
FACTORY_MAX_SAMPLE_GAP_S = .2  # Below half a turn at the host stop threshold.
FACTORY_ZERO_OFFSET_COUNTS = 32
FACTORY_STILL_SPAN_COUNTS = 8


class InternalDrive(RtuDrive):
    stop_writes = RtuDrive.stop_writes | {(24, 0), (0x98, 0)}
    forward_torque_limits = (14, 15)
    def __init__(self, port, log, temporary=False):
        super().__init__(port, log)
        self.temporary = temporary
    def write(self, address, value):
        allowed={5:(300,450),6:(150,300),7:(80,100),8:(100,125),22:(1,5),23:range(1,11),24:(*range(-5,6),100),
                 34:self.forward_torque_limits,35:(65522,65521),42:(0,500),53:(0,1),0x111:(0,)}
        if address not in allowed or value not in allowed[address]:
            raise ValueError("Outside internal-speed trial write bounds")
        if address in (5,6,7,8,34,35):
            if self.read(53)[0] or self.read(24)[0]:
                raise RuntimeError("Loop tuning requires disabled drive and zero reference")
            sample=self.monitor()
            require_still(sample)
            if sample['mode']!=1 or sample['outputs']!=18:
                raise RuntimeError("Loop tuning requires idle speed mode")
        if address==24 and value==100:
            if self.read(53)[0]!=0 or self.read(22)[0]!=5:
                raise RuntimeError("Original reference restoration requires disabled source5")
        self._write_verified(address, value)

    def write_factory_reference(self, rpm, *, before_write=None):
        """Send the fixed trial reference from the armed zero-reference state."""
        if type(rpm) is not int or abs(rpm) != FACTORY_TRIAL_RPM:
            raise ValueError("Outside factory trial reference bounds")
        source, limit, reference = self.read(22, 3)
        if (source, limit, reference) != (1, factory_pa_defaults()[23], 0) or self.read(53) != [1]:
            raise RuntimeError("Factory reference requires armed internal-speed mode at zero reference")
        if before_write is not None:
            before_write()
        self._write_verified(24, rpm)

    def _write_verified(self, address, value):
        wire_address = address + 0x80 if self.temporary and address in (22,23,24) else address
        body=struct.pack('>BBHH',1,6,wire_address,value & 0xffff)
        request=body+struct.pack('<H',crc16(body))
        if self.exchange(request)!=request or self.read(address)[0]!=(value & 0xffff):
            raise RuntimeError("Write acknowledgement or independent readback mismatch")


def stop(drive, log, on_sample=None, *, verify_encoder=False, preserve_panel_reference=False):
    failed=[]

    def clear(address):
        for attempt in range(2):
            try:
                drive.write(address, 0)
                return
            except Exception as exc:log.event('stop_write_error',address=address,attempt=attempt,error=str(exc))
        failed.append(address)

    clear(53)
    stored_reference = 0
    if preserve_panel_reference and not failed:
        try:
            if drive.read(22)[0] == 3 and drive.read(24)[0] == 100:
                stored_reference = 100
        except Exception as exc:
            log.event('stop_panel_reference_unverified', error=str(exc))
    if stored_reference == 0:
        clear(24)
    clear(0x111)
    if failed:raise RuntimeError('STOP UNVERIFIED; use physical emergency stop: '+repr(failed))
    samples=[]
    deadline=time.monotonic()+1.5
    while len(samples)<3 and time.monotonic()<deadline:
        sample=drive.monitor()
        if on_sample:on_sample(sample,'stopping')
        if sample['alarm']:raise RuntimeError(f"Drive alarm {sample['alarm']}")
        if sample['speed_rpm'] == 0 and (not verify_encoder or not sample['outputs'] & 8):
            samples.append(sample)
            if verify_encoder and len(samples) == 3:
                phases = [encoder_phase(row['encoder_words']) for row in samples]
                offsets = [encoder_phase_delta(phases[0], phase) for phase in phases]
                if max(offsets) - min(offsets) > FACTORY_STILL_SPAN_COUNTS:
                    samples.pop(0)
        else:
            samples.clear()
        time.sleep(.1)
    if len(samples)<3:raise RuntimeError('STOP UNVERIFIED: no three consecutive zero-speed samples')
    controls={a:drive.read(a)[0] for a in (53,24,0x111)}
    if (controls != {53: 0, 24: stored_reference, 0x111: 0}
            or (stored_reference and drive.read(22)[0] != 3)):
        raise RuntimeError('Stop readback changed')
    return {'confirmed':True,'samples':samples,'control_readback':controls}


class Cancelled(Exception):
    pass


def encoder_phase_delta(previous, current):
    """Shortest signed displacement between successive 17-bit single-turn phases."""
    if any(type(value) is not int or not 0 <= value < 131072 for value in (previous, current)):
        raise ValueError('Expected the 17-bit single-turn encoder phase')
    return (current - previous + 65536) % 131072 - 65536


def encoder_phase(words):
    if (len(words) != 2 or any(type(word) is not int for word in words)
            or not 0 <= words[0] <= 65535 or words[1] not in (0, 1)):
        raise ValueError('Expected low and high words of a 17-bit encoder phase')
    return words[0] | words[1] << 16


def factory_encoder_rate(previous, current, dt):
    if not .01 <= dt <= FACTORY_MAX_SAMPLE_GAP_S:
        raise RuntimeError('Encoder sample gap outside factory trial bounds')
    counts = encoder_phase_delta(encoder_phase(previous), encoder_phase(current))
    return counts * 60 / (dt * 131072)


def check_sustained_lag(window, now, progress, forward_rate, reference):
    """Track progress while below 1 motor rpm and stop on sustained lag."""
    if forward_rate >= 1:
        return None
    if window is None or progress - window[1] > 32:
        return now, progress
    if now - window[0] >= .5:
        raise RuntimeError(f'Encoder advanced no more than 32 counts in 0.5 s under a {reference} reference')
    return window


def encoder_rate(previous,current,dt):
    """Diagnostic only: modular LOW16 delta, assumed 2^17 counts/rev.

    Host read timing and drive register update timing limit this estimate.
    It is an extra early-stop guard, not calibrated output-table speed.
    At the retained10 RPM cap and dt<=0.5s, expected displacement is below
    half a LOW16 cycle. No decimal high/low display concatenation is used.
    """
    if not .01<=dt<=.5:raise RuntimeError('Encoder rate timing outside diagnostic bounds')
    if any(len(words)!=2 or any(type(v) is not int or not 0<=v<=65535 for v in words) for words in (previous,current)):
        raise RuntimeError('Unexpected encoder register word range')
    delta=(current[0]-previous[0]+32768)%65536-32768
    return delta/dt*60/131072


def is_factory_trial_profile(parameters):
    factory = factory_pa_defaults()
    expected = {**{address: factory[address] for address in DRIVE_LIMIT_PA},
                4: 1, 22: 1, 24: 0, 42: 0, 53: 0}
    return all(parameters.get(address) == value for address, value in expected.items())


def run(drive,log,execute=False,stage_zero=False,restore_target=None,seconds=.5,rpm=None,keep_speed_limit=False,
        cancel_event=None,on_sample=None,check_only=False,smoothing_ms=None,diagnostic_four_seconds=False,
        diagnostic_sustained=False,loaded_trial=False,preserve_factory_limits=False):
    diagnostic_duration=8 if diagnostic_sustained else 4 if diagnostic_four_seconds else None
    if rpm is None:
        rpm = FACTORY_TRIAL_RPM if preserve_factory_limits else 5
    if preserve_factory_limits and (stage_zero or restore_target is not None or smoothing_ms is not None
                                    or diagnostic_duration or loaded_trial):
        raise ValueError('Factory limits require the ordinary internal-speed profile')
    if loaded_trial and (stage_zero or restore_target is not None or smoothing_ms is not None
                         or diagnostic_duration or not keep_speed_limit or abs(rpm)!=5):
        raise ValueError('Loaded trial requires the unmodified 6 RPM / ±14% profile and a ±5 RPM reference')
    if preserve_factory_limits and (type(rpm) is not int or abs(rpm) != FACTORY_TRIAL_RPM
                                    or not .1 <= seconds <= FACTORY_TRIAL_SECONDS):
        raise ValueError('Factory trial requires ±100 motor rpm and at most 0.5 seconds')
    if not (.1<=seconds<=2 or seconds==diagnostic_duration):
        raise ValueError('Trial duration must be finite and within 0.1..2 seconds')
    if not preserve_factory_limits and (type(rpm) is not int or
                                        (rpm not in (-5,1,5) and not (diagnostic_duration and abs(rpm)==4))):
        raise ValueError('Trial reference must be within the documented diagnostic bounds')
    if smoothing_ms is not None and smoothing_ms not in (0,500):
        raise ValueError('Diagnostic S curve must be 0 or 500ms')
    result={'status':'started','motion_trigger_attempted':False,'motion_observed_in_feedback':False,
            'requested_motor_rpm':rpm,'requested_seconds':seconds,'measured_table_angle_deg':None}
    touched=False
    smoothing_original=None
    motion_clock = time.perf_counter if preserve_factory_limits else time.monotonic
    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():raise Cancelled('Stop requested')
    def observe(phase):
        sample=drive.monitor()
        if preserve_factory_limits and phase == 'moving':
            sample['feedback_perf_counter_s'] = motion_clock()
        if on_sample:on_sample(sample,phase)
        return sample
    try:
        if drive.read(71,3)!=[1,96,0]:raise RuntimeError('Communication fingerprint mismatch')
        original={a:drive.read(a)[0] for a in (4,21,22,23,24,53)}
        physical=drive.read(0x100,6);forced=drive.read(0x10F,5);virtual=drive.read(0x11E,2)
        baseline=observe('checking')
        result.update(original_parameters=original,physical_di=physical,forced_inputs=forced,virtual=virtual,baseline=baseline)
        if not execute:result['status']='inspection_complete';return result
        check_cancel()
        require_still(baseline)
        if diagnostic_duration:
            result['observed_speed_loop']={5:drive.read(5)[0],6:drive.read(6)[0]}
            result['observed_filters']={7:drive.read(7)[0],8:drive.read(8)[0]}
            loop=result['observed_speed_loop']
            known_curve_profile = (smoothing_ms == 500 and loop[5] == 450
                                   and (abs(rpm) == 4 and loop[6] in (300,450)
                                        or abs(rpm) == 5 and loop[6] == 300))
            known_loop=((loop[6]==150 and loop[5] in (150,200,300))
                        or (loop[5]==300 and loop[6] in (300,450)) or loop=={5:450,6:450} or known_curve_profile)
            known_curve = smoothing_ms is None or known_curve_profile
            if (seconds!=diagnostic_duration or not keep_speed_limit or not known_curve or stage_zero
                    or not known_loop or drive.read(95)[0]!=17 or (diagnostic_sustained and abs(rpm) not in (4,5))):
                raise RuntimeError('Extended diagnostic requires the specified duration, a bounded speed-loop profile, PA95=17 and the original 10 RPM cap')
        if preserve_factory_limits:
            limits = dict(zip((34, 35), drive.read(34, 2)))
            parameters = {**original, **limits, 42: drive.read(42)[0]}
            if (not is_factory_trial_profile(parameters) or baseline['mode'] != 1
                    or baseline['outputs'] != 18 or drive.read(95)[0] != 17):
                raise RuntimeError('Requires disabled internal-speed mode, zero reference and factory drive limits')
            result['observed_drive_limits'] = {address: parameters[address] for address in DRIVE_LIMIT_PA}
            result['host_speed_stop_rpm'] = FACTORY_HOST_STOP_RPM
        else:
            expected_source,expected_references=(1,(0,)) if restore_target or loaded_trial else (5,(0,100))
            if (original[4]!=1 or baseline['mode']!=1 or original[22]!=expected_source or original[24] not in expected_references
                    or original[53]!=0 or not 1<=original[21]<=10 or not 1<=original[23]<=10):
                raise RuntimeError('Prepared low-speed/source5/disabled baseline changed')
        if physical!=[1,2,3,4,0,0] or forced!=[0]*5 or virtual!=[0,0]:
            raise RuntimeError('Input configuration/state differs from verified baseline')
        if loaded_trial and (original[23]!=6 or drive.read(34,2)!=[14,(-14)&0xffff]
                             or drive.read(95)[0]!=17 or baseline['outputs']!=18):
            raise RuntimeError('带板试转要求禁用、限速 6 rpm、限矩 ±14%、17 位编码器')
        if keep_speed_limit and not loaded_trial and not preserve_factory_limits and (stage_zero or original[23]!=10):
            raise RuntimeError('Retaining the speed limit requires the existing 10 RPM baseline, without staging')
        if smoothing_ms is None and drive.read(42)[0]!=0:
            raise RuntimeError('Unrestored diagnostic PA42; inspect fault snapshot before another trial')
        if smoothing_ms is not None:
            smoothing_original=drive.read(42)[0]
            if smoothing_original!=0 or stage_zero:raise RuntimeError('S curve comparison requires verified PA42=0 without staging')
            result.update(original_smoothing_ms=smoothing_original,trial_smoothing_ms=smoothing_ms)
        trial_limit=original[23] if keep_speed_limit or preserve_factory_limits else 5
        result['trial_speed_limit_rpm']=trial_limit
        touched=True
        drive.write(24,0)
        if smoothing_ms is not None:drive.write(42,smoothing_ms)
        if not (keep_speed_limit or preserve_factory_limits):drive.write(23,trial_limit)
        if not (loaded_trial or preserve_factory_limits):drive.write(22,1)
        staged = observe('checking')
        require_still(staged)
        if stage_zero:
            result['staging_stop']=stop(drive,log,on_sample)
            result['staged_parameters']={a:drive.read(a)[0] for a in original}
            if result['staged_parameters']!={**original,22:1,23:5,24:0,53:0}:
                raise RuntimeError('Zero-reference stage readback mismatch')
            result['status']='zero_reference_staged_manual_restart_required'
            return result
        check_cancel()
        if preserve_factory_limits:
            zero_origin = encoder_phase(staged['encoder_words'])
            zero_offsets = []
            result['zero_reference_encoder_offsets'] = zero_offsets
        drive.write(53,1)
        result['zero_reference_enable_samples']=[]
        for _ in range(5):
            check_cancel()
            sample=observe('qualifying');require_still(sample)
            if sample['mode']!=1 or sample['speed_command_raw']!=0:
                raise RuntimeError('Actual mode or zero reference qualification failed')
            if (loaded_trial or preserve_factory_limits) and not sample['outputs'] & 8:
                raise RuntimeError('试转零速使能输出未确认')
            if preserve_factory_limits:
                offset = encoder_phase_delta(zero_origin, encoder_phase(sample['encoder_words']))
                zero_offsets.append(offset)
                if abs(offset) > FACTORY_ZERO_OFFSET_COUNTS:
                    raise RuntimeError('Zero-reference encoder offset exceeds trial bounds')
            result['zero_reference_enable_samples'].append(sample);time.sleep(.1)
        if preserve_factory_limits and max(zero_offsets[-3:]) - min(zero_offsets[-3:]) > FACTORY_STILL_SPAN_COUNTS:
            raise RuntimeError('Zero-reference encoder did not settle while enabled')
        check_cancel()
        if check_only:
            result['status']='zero_reference_enable_and_stop_verified'
            return result
        result['motion_trigger_attempted']=True
        samples=result['motion_samples']=[]
        previous_encoder=None
        capped_slow_since=None
        started = motion_clock()
        try:
            if preserve_factory_limits:
                drive.write_factory_reference(rpm)
            else:
                drive.write(24,rpm)
            reference_verified_at = motion_clock()
            while motion_clock() - started < seconds:
                check_cancel()
                sample=observe('moving');samples.append(sample)
                if diagnostic_duration or loaded_trial or preserve_factory_limits:
                    stamp = sample['feedback_perf_counter_s'] if preserve_factory_limits else motion_clock()
                    if preserve_factory_limits and previous_encoder is None and stamp - reference_verified_at > FACTORY_MAX_SAMPLE_GAP_S:
                        raise RuntimeError('First motion feedback was too late')
                    if previous_encoder is not None:
                        estimate = factory_encoder_rate if preserve_factory_limits else encoder_rate
                        sample['encoder_estimated_motor_rpm'] = estimate(
                            previous_encoder[0], sample['encoder_words'], stamp - previous_encoder[1])
                    previous_encoder=(sample['encoder_words'],stamp)
                if loaded_trial or preserve_factory_limits:
                    sample['torque_percent']=signed16(sample['raw'][7])
                sample['elapsed'] = motion_clock() - started
                log.event('internal_speed_feedback',**sample)
                if loaded_trial:
                    rate=sample.get('encoder_estimated_motor_rpm')
                    if not sample['outputs'] & 8 or max(abs(rate or 0),abs(sample['speed_rpm']))>=trial_limit:
                        raise RuntimeError('带板试转使能丢失或速度达到保护阈值')
                    if rate is not None and abs(rate)<=.25 and sample['speed_rpm']==0 and abs(sample['torque_percent'])>=14:
                        if capped_slow_since is None:capped_slow_since=stamp
                        if stamp-capped_slow_since>=.5:
                            raise RuntimeError('持续达到限矩且编码器几乎不动，触发停机')
                    else:
                        capped_slow_since=None
                host_limit = FACTORY_HOST_STOP_RPM if preserve_factory_limits else 8
                if abs(sample.get('encoder_estimated_motor_rpm',0)) > host_limit:
                    raise RuntimeError(f'Encoder rate early-stop guard exceeded {host_limit} estimated motor RPM')
                if preserve_factory_limits and not sample['outputs'] & 8:
                    raise RuntimeError('Drive enable output lost during trial')
                if sample['alarm'] or sample['mode']!=1 or sample['inputs'] or abs(sample['speed_rpm'])>(3 if rpm==1 else host_limit):
                    raise RuntimeError('Alarm/mode/input/overspeed check failed')
                if getattr(log,'error',None):raise RuntimeError('Logging failed during motion')
                time.sleep(.02)
        finally:
            result['motion_interval_until_stop_attempt_s'] = motion_clock() - started
            result['motion_observed_in_feedback']=any(s['speed_rpm']!=0 for s in samples)
            result['post_motion_stop']=stop(drive,log,on_sample,verify_encoder=preserve_factory_limits)
        result['motion_observed_in_feedback']=any(s['speed_rpm']!=0 for s in samples)
        result['status']='motor_motion_and_stop_verified' if result['motion_observed_in_feedback'] else 'stop_verified_but_no_motion_observed'
    except Cancelled as exc:result.update(status='cancel_requested',error=str(exc))
    except BaseException as exc:result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        if touched:
            try:
                result['cleanup_stop']=stop(drive,log,on_sample,verify_encoder=preserve_factory_limits)
                if result['status']!='zero_reference_staged_manual_restart_required':
                    target=restore_target if restore_target is not None else original
                    if not (loaded_trial or preserve_factory_limits):drive.write(22,target[22])
                    drive.write(24,target[24])
                    if not (loaded_trial or preserve_factory_limits):drive.write(23,target[23])
                    if smoothing_original is not None:
                        drive.write(42,smoothing_original)
                        result['restored_smoothing_ms']=drive.read(42)[0]
                        if result['restored_smoothing_ms']!=smoothing_original:raise RuntimeError('S curve restoration mismatch')
                    restored={a:drive.read(a)[0] for a in original}
                    if restored!=target or drive.read(0x100,6)!=physical:
                        raise RuntimeError('Restoration readback mismatch')
                    if preserve_factory_limits and drive.read(34, 2) != [limits[34], limits[35]]:
                        raise RuntimeError('Drive torque limits changed during the trial')
                    result['restored_parameters']=restored
                    if preserve_factory_limits and result['status'] == 'zero_reference_enable_and_stop_verified':
                        final = result['cleanup_stop']['samples'][-1]
                        offset = encoder_phase_delta(zero_origin, encoder_phase(final['encoder_words']))
                        result['zero_reference_stopped_offset'] = offset
                        if abs(offset) > FACTORY_ZERO_OFFSET_COUNTS:
                            result.update(status='failed', error='Zero-reference stopped offset exceeds trial bounds')
                    if result['status']=='cancel_requested':result['status']='cancelled_and_stop_verified'
            except Exception as exc:
                result['cleanup_error']=str(exc)
                result['status']='stop_unverified_use_physical_emergency_stop' if 'cleanup_stop' not in result else 'restore_failed_motor_disable_verified'
        log.event('internal_speed_result',**result)
    return result


def main():
    import serial
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM3');parser.add_argument('--execute',action='store_true')
    parser.add_argument('--seconds',type=float,default=FACTORY_TRIAL_SECONDS,help='Bounded motion interval, 0.1..0.5 seconds')
    parser.add_argument('--diagnostic-four-seconds',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--rpm',type=int,choices=(-FACTORY_TRIAL_RPM,FACTORY_TRIAL_RPM),default=FACTORY_TRIAL_RPM,
                        help='Signed motor reference; table direction needs physical identification')
    parser.add_argument('--keep-speed-limit',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--smoothing-ms',type=int,choices=(0,500),help=argparse.SUPPRESS)
    parser.add_argument('--temporary',action='store_true',help='Use the PA +0x80 alias for the reference; enable stays standard')
    parser.add_argument('--stage-zero',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--restore-from',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.stage_zero or args.keep_speed_limit or args.diagnostic_four_seconds or args.smoothing_ms is not None or args.restore_from:
        parser.error('The original low-limit CLI profiles have been retired')
    if args.execute:
        guard = Path(__file__).resolve().parents[1] / 'configs' / 'turntable_motion_guard.json'
        reason = motion_lock_reason(guard)
        if reason:
            parser.error(reason)
    if not .1<=args.seconds<=FACTORY_TRIAL_SECONDS:
        parser.error('--seconds must be within 0.1..0.5')
    root=Path('results/turntable_jog');root.mkdir(parents=True,exist_ok=True)
    key=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'_internal'
    log=Journal(root/(key+'.jsonl'));result={'status':'failed'}
    try:
        with serial.Serial(args.port,9600,bytesize=8,parity='N',stopbits=2,timeout=.01,write_timeout=.3) as port:
            result=run(InternalDrive(port,log,args.temporary),log,execute=args.execute,seconds=args.seconds,rpm=args.rpm,
                       preserve_factory_limits=True)
            result['port']=args.port
            result['temporary_pa_reference']=args.temporary
    except BaseException as exc:result['error']=f'{type(exc).__name__}: {exc}'
    finally:
        log.close();path=root/(key+'.json')
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','error','motion_trigger_attempted','motion_observed_in_feedback','cleanup_error') if k in result},ensure_ascii=False))
    print('Report:',path.resolve())
    return 0 if result['status'] in ('inspection_complete','motor_motion_and_stop_verified') else 1


if __name__=='__main__':raise SystemExit(main())
