"""Finite P100S position execution, pending acceptance on the current assembly.

No CLI or automatic startup path enables this module. It uses an existing serial
owner and requires an explicit current site confirmation. It never writes drive
limits, loop gains, electronic gearing, EEPROM commands or resets.
"""
import struct
import time

from p100s_jog import RtuDrive, check_cancel, crc16
from p100s_position import (PR_MODE, PR_DELAY, PR_PULSES, PR_SPEED, PR_TRIGGER,
                            PositionCompletion, RelativePositionPlan, counter_delta,
                            inspect_position_configuration, signed32)
from p100s_internal_speed import encoder_phase, encoder_phase_delta, FACTORY_STILL_SPAN_COUNTS


class PositionDrive(RtuDrive):
    stop_writes = RtuDrive.stop_writes | {(24, 0), (PR_TRIGGER, 0), (PR_PULSES, 0)}

    def write(self, address, value):
        ranges = {14: (0, 3), 24: (0, 100), 53: (0, 1), 0x111: (0,),
                  PR_MODE: (0, 1), PR_DELAY: range(201), PR_PULSES: range(-10000, 10001),
                  PR_SPEED: range(5001), PR_TRIGGER: (0, 8)}
        if type(value) is not int or address not in ranges or value not in ranges[address]:
            raise ValueError('位置控制写入超出允许的地址或数值')
        immediate_stop = (address, value) in ((53, 0), (24, 0), (PR_TRIGGER, 0), (0x111, 0))
        if not immediate_stop:
            if address == PR_TRIGGER:
                if self.read(53) != [1]:
                    raise RuntimeError('位置触发前未确认软件使能')
            else:
                sample = self.monitor()
                if (self.read(53) != [0] or sample['outputs'] & 8 or sample['speed_rpm']
                        or sample['mode'] != 0 or sample['inputs']):
                    raise RuntimeError('位置参数写入及使能必须从撤能、停稳的位置模式开始')
                if sample['alarm'] and (address, value) != (PR_PULSES, 0):
                    raise RuntimeError('报警未解除，禁止配置或使能')
                if address == 53 and abs(signed32(sample['raw'][5:7])) > 32:
                    raise RuntimeError('位置残留误差过大，禁止重新使能')
        body = struct.pack('>BBHH', 1, 6, address, value & 0xffff)
        request = body + struct.pack('<H', crc16(body))
        # Never retry an ambiguous enable or rising edge: the motor may already
        # have accepted it. The caller enters its stop path on any failure.
        if self.exchange(request) != request or self.read(address) != [value & 0xffff]:
            raise RuntimeError(f'位置写入应答或读回不符：{address:#x}')


def position_action_diagnostics(report):
    """Describe observed execution, without treating ACK or stillness as arrival."""
    samples = report['motion_samples']
    baseline = report.get('motion_baseline')
    commands = ([counter_delta(signed32(baseline['raw'][3:5]), signed32(s['raw'][3:5]))
                 for s in samples] if baseline else [])
    if not report['motion_trigger_attempted']:
        code, message = 'not_attempted', '未尝试非零位置触发'
    elif not commands:
        code, message = 'feedback_unavailable', '触发后未取得运动反馈，执行情况未知'
    elif report['motor_target_reached']:
        code, message = 'target_observed', '运动期间已核对电机目标；撤能及恢复结果另行记录'
    elif not any(commands):
        code, message = 'no_command_progress_observed', '采样期间未观察到位置指令推进；原因未定'
    else:
        code, message = 'target_not_verified', '已观察到位置指令变化，未确认电机到位'
    return dict(code=code, message=message, sample_count=len(samples),
                command_delta_range_counts=[min(commands), max(commands)] if commands else None,
                observed_speed_range_motor_rpm=([min(s['speed_rpm'] for s in samples),
                                                max(s['speed_rpm'] for s in samples)] if samples else None),
                observed_alarm_codes=sorted({s['alarm'] for s in samples}),
                observation_failure=next((s['observation_error'] for s in reversed(samples)
                                          if 'observation_error' in s), None),
                stop_confirmed=(report['status'] != 'stop_unverified_use_physical_emergency_stop'
                                and bool(report.get('recovery_stop', report.get('stop', {})).get('confirmed'))),
                configuration_restored=report.get('configuration_restored', False),
                table_target_reached=None, automatic_retry_allowed=False)


def _stopped(drive, report, publish):
    """Attempt all stop paths; distinguish a latched fault from an unknown stop."""
    errors = report.setdefault('stop_write_errors', [])
    for address in (53, PR_TRIGGER, 24, 0x111):
        for attempt in range(2):
            try:
                drive.write(address, 0)
                break
            except Exception as exc:
                errors.append(dict(address=address, attempt=attempt + 1, error=str(exc)))
    samples = []
    deadline = time.perf_counter() + 2.
    while time.perf_counter() < deadline:
        sample = drive.monitor()
        publish(sample, 'position_stopping')
        if sample['speed_rpm'] == 0 and not sample['outputs'] & 8:
            samples.append(sample)
            samples = samples[-3:]
            if len(samples) == 3:
                origin = encoder_phase(samples[0]['encoder_words'])
                offsets = [encoder_phase_delta(origin, encoder_phase(row['encoder_words'])) for row in samples]
                if max(offsets) - min(offsets) <= FACTORY_STILL_SPAN_COUNTS:
                    controls = {a: drive.read(a)[0] for a in (53, PR_TRIGGER, 24, 0x111)}
                    if any(controls.values()):
                        raise RuntimeError('撤能或触发清零未确认')
                    return dict(confirmed=True, samples=samples, controls=controls,
                                alarm_codes=sorted({row['alarm'] for row in samples}))
        else:
            samples.clear()
        time.sleep(.08)
    raise RuntimeError('未确认撤能及连续三帧停稳，请使用现场急停')


def run_position_action(drive, log, plan=None, *, site_confirmed=False, cancel_event=None, on_sample=None,
                        completion_delay_ms=0):
    """Check a zero move, or execute one relative motor target and disable.

    `plan=None` only qualifies zero displacement. A nonzero plan performs that
    qualification first, disables, programs the finite target while disabled,
    then enables and sends exactly one nonzero trigger. The caller must retain
    the result and must not automatically retry a failed action.
    """
    if site_confirmed is not True:
        raise ValueError('位置动作需要当前现场确认')
    if plan is not None and not isinstance(plan, RelativePositionPlan):
        raise ValueError('位置动作需要明确的相对电机位置计划')
    if type(completion_delay_ms) is not int or completion_delay_ms not in (0, 1):
        raise ValueError('位置触发对照只支持明确的 0 或 1 ms 完成延时')
    report = dict(status='not_started', plan=plan.describe() if plan else None,
                  completion_delay_ms=completion_delay_ms,
                  zero_trigger_attempted=False, motion_trigger_attempted=False,
                  motion_samples=[], zero_samples=[], parameter_writes_attempted=[],
                  motor_target_reached=False, motor_target_retained_after_disable=False,
                  table_target_reached=None, observer_errors=[])
    touched = False
    original = expected_pa = expected_pr = None
    tracker = None

    def publish(sample, phase):
        try:
            log.event('position_feedback', phase=phase, **sample)
            if on_sample:
                on_sample(sample, phase)
        except Exception as exc:
            report['observer_errors'].append(str(exc))

    def check():
        check_cancel(cancel_event)
        if getattr(log, 'error', None) or report['observer_errors']:
            raise RuntimeError('位置反馈记录或界面回调失败')

    def write(address, value):
        nonlocal touched
        check()
        touched = True
        report['parameter_writes_attempted'].append([address, value])
        drive.write(address, value)

    def verify_profile(enabled=False):
        expected = {**expected_pa, 53: int(enabled)}
        if any(drive.read(a) != [word] for a, word in expected.items()):
            raise RuntimeError('位置控制参数在执行前发生变化')
        if (drive.read(PR_MODE, 26) != expected_pr or drive.read(0x10f, 5) != [0] * 5
                or drive.read(0x11e, 2) != [0, 0] or drive.read(0x100, 6) != original['input_map']
                or drive.read(0x114, 5) != original['output_map']):
            raise RuntimeError('位置槽、触发或输入输出配置发生变化')

    def zero_window(origin, phase):
        samples = []
        start_phase = encoder_phase(origin['encoder_words'])
        start_position = signed32(origin['raw'][1:3])
        start_command = signed32(origin['raw'][3:5])
        zero_limit = 80 if plan and plan.command_pulses < 0 else 32
        for _ in range(10 if plan and plan.command_pulses < 0 else 5):
            check()
            sample = drive.monitor()
            publish(sample, phase)
            report['zero_samples'].append(sample)
            offset = encoder_phase_delta(start_phase, encoder_phase(sample['encoder_words']))
            if (sample['mode'] != 0 or sample['alarm'] or sample['inputs'] or sample['speed_rpm']
                    or not sample['outputs'] & 8 or abs(offset) > zero_limit
                    or abs(counter_delta(start_position, signed32(sample['raw'][1:3]))) > zero_limit
                    or counter_delta(start_command, signed32(sample['raw'][3:5])) != 0
                    or abs(signed32(sample['raw'][5:7])) > 32):
                raise RuntimeError('零位移使能或零触发检查异常')
            samples.append(sample)
            if len(samples) >= 3:
                offsets = [encoder_phase_delta(start_phase, encoder_phase(row['encoder_words'])) for row in samples[-3:]]
                if max(offsets) - min(offsets) <= FACTORY_STILL_SPAN_COUNTS and len(samples) >= 5:
                    return sample
            time.sleep(.08)
        raise RuntimeError('零位移检查未获得稳定窗口')

    try:
        check()
        original = report['before'] = inspect_position_configuration(drive, cancel_event=cancel_event)
        if not original['baseline_compatible'] or original['active_mode'] != 0:
            raise RuntimeError('请先在撤能状态下完成位置模式及参数核对：' + '；'.join(original['issues']))
        if original['pr'][0] not in (0, 1) or not 0 <= original['pr'][1] <= 200:
            raise RuntimeError('内部位置模式或完成延时无效')
        if any(not 0 <= value <= 5000 for value in original['pr'][4::3]):
            raise RuntimeError('内部位置速度超出手册范围，无法准备或恢复配置')
        expected_pa = original['pa'].copy()
        expected_pr = original['pr'].copy()
        for address, value in ((24, 0), (PR_MODE, 1), (PR_DELAY, completion_delay_ms), (PR_SPEED, 100), (14, 3)):
            write(address, value)
            if address >= PR_MODE:
                expected_pr[address - PR_MODE] = value
            else:
                expected_pa[address] = value
        verify_profile()
        check()
        origin = drive.monitor()
        write(53, 1)
        zero_window(origin, 'position_zero_enable')
        check()
        report['zero_trigger_attempted'] = True
        write(PR_TRIGGER, 8)
        # This zero edge has no travel. Clearing it does not cancel a nonzero move.
        write(PR_TRIGGER, 0)
        zero_window(origin, 'position_zero_trigger')
        report['zero_stop'] = _stopped(drive, report, publish)
        if any(report['zero_stop']['alarm_codes']):
            raise RuntimeError('零位移预检后出现驱动器报警')
        check()
        if plan is None:
            report['status'] = 'position_zero_and_stop_verified'
        else:
            write(PR_PULSES, plan.command_pulses)
            expected_pr[3] = plan.command_pulses & 0xffff
            verify_profile()
            origin = drive.monitor()
            write(53, 1)
            zero_window(origin, 'position_pretrigger')
            # Bulk readback is done while the target has not been triggered.
            verify_profile(enabled=True)
            check()
            baseline = drive.monitor()
            report['motion_baseline'] = baseline
            tracker = PositionCompletion(plan, baseline, time.perf_counter())
            report['motion_trigger_attempted'] = True
            write(PR_TRIGGER, 8)
            cleared = False
            while True:
                check()
                sample = drive.monitor()
                timestamp = time.perf_counter()
                sample = {**sample, 'elapsed_s': timestamp - tracker.started}
                # Retain the triggering feedback even when validation raises.
                # In particular, an alarm or timeout must not disappear from
                # the report merely because that frame was not valid motion.
                report['motion_samples'].append(sample)
                try:
                    evidence = tracker.observe(sample, timestamp)
                except Exception as exc:
                    sample['observation_error'] = str(exc)
                    publish(sample, 'position_moving')
                    raise
                sample.update(evidence)
                publish(sample, 'position_moving')
                check()
                if not cleared:
                    write(PR_TRIGGER, 0)
                    cleared = True
                if evidence['motor_target_reached']:
                    report['motor_target_reached'] = True
                    report['status'] = 'position_target_reached_pending_stop'
                    break
                time.sleep(.02)
    except InterruptedError as exc:
        report.update(status='position_cancelled', error=str(exc))
    except Exception as exc:
        report.update(status='position_failed', error=str(exc))
    finally:
        if touched:
            try:
                report['stop'] = _stopped(drive, report, publish)
            except Exception as exc:
                report.update(status='stop_unverified_use_physical_emergency_stop', stop_error=str(exc))
            else:
                final = report['stop']['samples'][-1]
                report['requires_position_recovery'] = abs(signed32(final['raw'][5:7])) > 32
                try:
                    # Zero the dormant displacement even after a fault. Only
                    # restore other parameters once disabled/no-fault is proven.
                    drive.write(PR_PULSES, 0)
                    if any(report['stop']['alarm_codes']):
                        raise RuntimeError('已撤能停稳但报警仍在，保留配置供诊断')
                    if tracker and report['motor_target_reached']:
                        actual = counter_delta(tracker.position_origin, signed32(final['raw'][1:3]))
                        last = report['motion_samples'][-1]
                        extra = encoder_phase_delta(encoder_phase(last['encoder_words']), encoder_phase(final['encoder_words']))
                        encoder_total = last['encoder_delta_counts'] + extra
                        report['settled_position_delta_counts'] = actual
                        report['settled_encoder_delta_counts'] = encoder_total
                        target = plan.target_encoder_counts
                        if (abs(actual - target) > plan.motor_tolerance_counts
                                or abs(encoder_total - target) > plan.motor_tolerance_counts):
                            report.update(status='position_target_lost_after_disable',
                                          error='撤能后电机位置超出目标范围')
                        else:
                            report['motor_target_retained_after_disable'] = True
                    for address, value in ((14, original['pa'][14]), (PR_SPEED, original['pr'][4]),
                                           (PR_DELAY, original['pr'][1]), (PR_MODE, original['pr'][0]),
                                           (24, original['pa'][24])):
                        drive.write(address, value)
                    restored_pa = {a: drive.read(a)[0] for a in original['pa']}
                    if restored_pa != original['pa'] or drive.read(PR_MODE, 26) != original['pr']:
                        raise RuntimeError('原位置配置恢复读回不一致')
                    final_samples = report['final_stopped_samples'] = []
                    for _ in range(3):
                        sample = drive.monitor()
                        publish(sample, 'position_final_readback')
                        if (sample['alarm'] or sample['inputs'] or sample['speed_rpm']
                                or sample['mode'] != 0 or sample['outputs'] & 8):
                            raise RuntimeError('恢复配置后的撤能末态复读异常')
                        final_samples.append(sample)
                        time.sleep(.08)
                    final_origin = encoder_phase(final_samples[0]['encoder_words'])
                    offsets = [encoder_phase_delta(final_origin, encoder_phase(row['encoder_words'])) for row in final_samples]
                    if max(offsets) - min(offsets) > FACTORY_STILL_SPAN_COUNTS:
                        raise RuntimeError('恢复配置后编码器未稳定')
                    last = final_samples[-1]
                    report['requires_position_recovery'] = abs(signed32(last['raw'][5:7])) > 32
                    if tracker and report['motor_target_reached']:
                        actual = counter_delta(tracker.position_origin, signed32(last['raw'][1:3]))
                        report['final_position_delta_counts'] = actual
                        if abs(actual - plan.target_encoder_counts) > plan.motor_tolerance_counts:
                            report.update(status='position_target_lost_after_disable',
                                          motor_target_retained_after_disable=False,
                                          error='恢复配置后的电机位置超出目标范围')
                    report['configuration_restored'] = True
                    if report['status'] == 'position_target_reached_pending_stop':
                        report['status'] = 'position_target_and_stop_verified'
                except Exception as exc:
                    report.update(status='position_stopped_configuration_unverified', restore_error=str(exc),
                                  motor_target_retained_after_disable=False)
                    # A failed restoration can mean another input/actor changed
                    # the state after the first stop. Reconfirm instead of reusing it.
                    try:
                        report['recovery_stop'] = _stopped(drive, report, publish)
                        final = report['recovery_stop']['samples'][-1]
                        report['requires_position_recovery'] = abs(signed32(final['raw'][5:7])) > 32
                    except Exception as stop_exc:
                        report.update(status='stop_unverified_use_physical_emergency_stop',
                                      stop_error=str(stop_exc))
        report['execution_diagnostics'] = position_action_diagnostics(report)
        try:
            log.event('position_action_result', **report)
        except Exception as exc:
            report['report_error'] = str(exc)
        if getattr(log, 'error', None) or report['observer_errors'] or report.get('report_error'):
            report['logging_error'] = getattr(log, 'error', None) or report.get('report_error') or report['observer_errors'][-1]
            if report['status'] in ('position_target_and_stop_verified', 'position_zero_and_stop_verified'):
                report['status'] = 'position_recording_failed'
    return report
