"""One protected reverse Pr step, using the workbench's existing serial owner."""
import p100s_pr_stage as pr
from p100s_stability_campaign import commissioning_records


def short_pr_records():
    return commissioning_records(require_mount=True, small_pr_step=True)


def reverse_pr_step(port, log, cancel, on_sample, *, position_gain=40, speed_gain=300, expected_origin=None,
                    hold_probe=False, startup_compare=False, speed_integral_ms=300, reverse_torque_comparison=False,
                    pr_speed=4, position_filter_word=pr.TEST_POSITION_FILTER, pulses=pr.SHORTER_STEP_PULSES,
                    speed_feedback_filter=pr.BASE_SPEED_FEEDBACK_FILTER, feedforward_gain=0, position_filter_type=0,
                    acceleration_ms=pr.BASE_ACCELERATION_MS):
    lower_position_gain = position_gain == pr.LOW_FILTERED_POSITION_GAIN
    if lower_position_gain and not (
            expected_origin is not None and speed_integral_ms == 150 and speed_gain == 300 and pr_speed == 4
            and position_filter_word == pr.TEST_POSITION_FILTER and pulses == pr.SHORTER_STEP_PULSES
            and speed_feedback_filter == pr.BASE_SPEED_FEEDBACK_FILTER and acceleration_ms == pr.BASE_ACCELERATION_MS
            and not (hold_probe or startup_compare or reverse_torque_comparison or feedforward_gain or position_filter_type)):
        raise ValueError('PA9=20 只用于指定起点的 PA6=150 反向 192 脉冲单变量对照')
    if position_gain not in (40, pr.HIGHER_SHORT_POSITION_GAIN, pr.LOW_FILTERED_POSITION_GAIN) or (
            position_gain != 40 and expected_origin is None):
        raise ValueError('PA9 增益对照需要指定基线起点')
    if speed_gain not in (300, pr.HIGHER_SHORT_SPEED_GAIN) or (speed_gain != 300 and
                                                            (position_gain != 40 or expected_origin is None)):
        raise ValueError('PA5=350 对照需要 PA9=40 和基线起点')
    if hold_probe and (position_gain != 40 or speed_gain != 300):
        raise ValueError('HOLD 对照需要已验证的 PA9=40、PA5=300')
    if ((startup_compare and (position_gain != 40 or speed_gain != 300 or expected_origin is None or hold_probe))
            or speed_integral_ms not in (150, pr.INTERMEDIATE_SHORT_INTEGRAL, 300)
            or (startup_compare and speed_integral_ms == pr.INTERMEDIATE_SHORT_INTEGRAL)):
        raise ValueError('起步对照需要配对起点，并固定 PA9=40、PA5=300')
    if speed_integral_ms in (150, pr.INTERMEDIATE_SHORT_INTEGRAL) and (
            (position_gain != 40 and not lower_position_gain) or speed_gain != 300 or expected_origin is None or hold_probe):
        raise ValueError('PA6=150/225 对照需要指定起点，并固定 PA9=40、PA5=300')
    if reverse_torque_comparison and (speed_integral_ms not in (150, pr.INTERMEDIATE_SHORT_INTEGRAL) or startup_compare):
        raise ValueError('反向 15% 限矩对照仅用于 PA6=150/225 的到位保持测试')
    if pr_speed != 4 and not (pr_speed == 3 and reverse_torque_comparison and speed_integral_ms == 150):
        raise ValueError('3 rpm 仅用于 PA6=150 的反向 15% 限矩对照')
    if position_filter_word != pr.TEST_POSITION_FILTER and not (
            position_filter_word == pr.INTERMEDIATE_POSITION_FILTER and expected_origin is not None
            and position_gain == 40 and speed_gain == 300 and speed_integral_ms == 300 and pr_speed == 4
            and not (reverse_torque_comparison or startup_compare or hold_probe)):
        raise ValueError('PA19=700 仅用于指定起点的受保护反向短步')
    if pulses != pr.SHORTER_STEP_PULSES and not (
            pulses == pr.PROBE_STEP_PULSES and expected_origin is not None and speed_integral_ms == 150
            and pr_speed == 4 and position_filter_word == pr.TEST_POSITION_FILTER
            and not (reverse_torque_comparison or startup_compare or hold_probe)):
        raise ValueError('64 脉冲仅用于指定起点的 PA6=150 短步诊断')
    if speed_feedback_filter != pr.BASE_SPEED_FEEDBACK_FILTER and not (
            speed_feedback_filter == pr.TEST_SPEED_FEEDBACK_FILTER and expected_origin is not None
            and speed_integral_ms == 150 and pr_speed == 4 and position_filter_word == pr.TEST_POSITION_FILTER
            and pulses == pr.SHORTER_STEP_PULSES and not (reverse_torque_comparison or startup_compare or hold_probe)):
        raise ValueError('PA8=125 仅用于指定起点的 PA6=150 反向 192 脉冲')
    if feedforward_gain and not (
            feedforward_gain == pr.TEST_FEEDFORWARD_GAIN and expected_origin is not None
            and speed_integral_ms == 150 and pr_speed == 4 and position_filter_word == pr.TEST_POSITION_FILTER
            and pulses == pr.SHORTER_STEP_PULSES and speed_feedback_filter == pr.BASE_SPEED_FEEDBACK_FILTER
            and not (reverse_torque_comparison or startup_compare or hold_probe)):
        raise ValueError('PA101=10 仅用于指定起点的 PA6=150 反向 192 脉冲')
    if position_filter_type and not (
            position_filter_type == pr.EXPONENTIAL_POSITION_FILTER and expected_origin is not None
            and speed_integral_ms == 150 and pr_speed == 4 and position_filter_word == pr.TEST_POSITION_FILTER
            and pulses == pr.SHORTER_STEP_PULSES and speed_feedback_filter == pr.BASE_SPEED_FEEDBACK_FILTER
            and not (reverse_torque_comparison or startup_compare or hold_probe or feedforward_gain)):
        raise ValueError('PA100=1 仅用于指定起点的 PA6=150 反向 192 脉冲')
    if acceleration_ms != pr.BASE_ACCELERATION_MS and not (
            acceleration_ms == pr.TEST_ACCELERATION_MS and expected_origin is not None
            and speed_integral_ms == 150 and pr_speed == 4 and position_filter_word == pr.TEST_POSITION_FILTER
            and pulses == pr.SHORTER_STEP_PULSES and speed_feedback_filter == pr.BASE_SPEED_FEEDBACK_FILTER
            and not (reverse_torque_comparison or startup_compare or hold_probe or feedforward_gain or position_filter_type)):
        raise ValueError('PA40=10000 仅用于指定起点的 PA6=150 反向 192 脉冲')
    torque_limits = pr.REVERSE_TORQUE_COMPARISON if reverse_torque_comparison else pr.SHORT_TORQUE_LIMITS
    result = {'status': 'pr_not_started', 'stage': {}, 'restart': {}, 'motion': {}, 'restore': {}}
    result.update(position_gain=position_gain, speed_gain=speed_gain, pr_speed_rpm=pr_speed)
    result['torque_limits_percent'] = [torque_limits[34], pr.signed16(torque_limits[35])]
    records = short_pr_records()
    result['commissioning_records'] = records
    setup = pr.StageDrive(port, log)
    observation = None
    if hold_probe:
        from p100s_pr_hold import HoldPrDrive, HoldObservation, check_zero_hold
        drive = HoldPrDrive(port, log)
        observation = HoldObservation(result.setdefault('hold', {}))
    else:
        drive = pr.FinitePrDrive(port, log)

    def check_limits():
        if drive.read(23)[0] != 6 or drive.read(34, 2) != list(pr.SHORT_TORQUE_LIMITS.values()):
            raise RuntimeError('需要 PA23=6 和 PA34/35=+14/-14，未更改限值')

    def check_start():
        if cancel.is_set() or log.error or short_pr_records() != records:
            raise RuntimeError('短步已取消或现场验收记录变化')

    motion = result['motion']
    staged = False
    torque_write_attempted = False
    feedforward_write_attempted = False
    filter_type_write_attempted = False
    try:
        check_start()
        check_limits()
        if drive.read(pr.POSITION_FEEDFORWARD, 2) != [0, pr.BASE_FEEDFORWARD_FILTER]:
            raise RuntimeError('需要 PA101=0 和 PA102=100 的停机配置')
        if expected_origin is not None and abs(pr.encoder_count(drive.monitor()) - expected_origin) > pr.INDEX_TOLERANCE:
            raise RuntimeError('当前编码器超出基线起点窗口')
        if drive.read(pr.POSITION_FILTER)[0] != pr.BASE_POSITION_FILTER or drive.read(pr.POSITION_FILTER_TYPE)[0] != 0:
            raise RuntimeError('需要已验证的 PA19=100、PA100=0 停机配置')
        pr.apply_profile(setup, log, result['stage'])
        staged = True
        check_start()
        pr.soft_restart(setup, log, result['restart'])
        if result['restart']['status'] != 'position_mode_verified_after_soft_restart':
            raise RuntimeError('未确认进入位置模式')
        check_limits()
        filter_setting = (pr.POSITION_FILTER, position_filter_word)
        integral_setting = (6, speed_integral_ms)
        filter_profile = ((filter_setting, integral_setting) if speed_integral_ms == pr.INTERMEDIATE_SHORT_INTEGRAL
                          else (integral_setting, filter_setting))
        gain_setting = ((9, position_gain),)
        tuning = gain_setting + filter_profile if position_gain == 40 else filter_profile + gain_setting
        if speed_gain != 300:
            tuning += ((5, speed_gain),)
        if pr_speed != 4:
            tuning += ((pr.PR_SPEED, pr_speed),)
        if speed_feedback_filter != pr.BASE_SPEED_FEEDBACK_FILTER:
            tuning += ((8, speed_feedback_filter),)
        if acceleration_ms != pr.BASE_ACCELERATION_MS:
            tuning += ((40, acceleration_ms),)
        for address, value in tuning:
            check_start()
            drive.write(address, value)
        check_start()
        if reverse_torque_comparison:
            torque_write_attempted = True
            drive.write(35, torque_limits[35])
            check_start()
        if feedforward_gain:
            feedforward_write_attempted = True
            drive.write(pr.POSITION_FEEDFORWARD, feedforward_gain)
            check_start()
        if position_filter_type:
            filter_type_write_attempted = True
            drive.write(pr.POSITION_FILTER_TYPE, position_filter_type)
            check_start()
        if hold_probe:
            check_zero_hold(drive, log, result.setdefault('zero_hold', {}), cancel)
            check_start()
        pr.check_finite_step(drive, log, motion, -1, torque_limits=torque_limits,
                             position_gain=position_gain, speed_gain=speed_gain, speed_integral_ms=speed_integral_ms,
                             pr_speed=pr_speed,
                             compare_position_filter=True,
                             small_step=True, small_step_pulses=pulses,
                             cancel_event=cancel, on_sample=on_sample, expected_origin=expected_origin,
                             cancel_reason='操作员已取消短步', hold_probe=observation,
                             settle_hold_s=0 if hold_probe or startup_compare else .6,
                             startup_compare=startup_compare, trace_stop=not hold_probe,
                             position_filter_word=position_filter_word, speed_feedback_filter=speed_feedback_filter,
                             feedforward_gain=feedforward_gain, position_filter_type=position_filter_type,
                             acceleration_ms=acceleration_ms)
        if hold_probe:
            result['status'] = 'pr_hold_observation_complete'
        elif startup_compare:
            result['status'] = 'pr_startup_observation_complete'
        else:
            result['status'] = 'pr_motor_target_verified'
    except Exception as exc:
        result['error'] = str(exc)
        if motion.get('status') == 'stop_unverified':
            result['status'] = 'stop_unverified_use_physical_emergency_stop'
        elif motion.get('lag_stop'):
            result['status'] = 'pr_lag_stop'
        elif motion.get('after') and cancel.is_set():
            result['status'] = 'cancelled_and_stop_verified'
        elif motion.get('after'):
            result['status'] = 'pr_protected_stop'
    finally:
        if staged:
            try:
                if filter_type_write_attempted:
                    actual = drive.read(pr.POSITION_FILTER_TYPE)[0]
                    if actual == position_filter_type:
                        drive.write(pr.POSITION_FILTER_TYPE, 0)
                    if drive.read(pr.POSITION_FILTER_TYPE)[0] != 0:
                        raise RuntimeError('未确认恢复原 PA100')
                    result['position_filter_type_restored'] = True
                if feedforward_write_attempted:
                    actual = drive.read(pr.POSITION_FEEDFORWARD, 2)
                    if actual == [feedforward_gain, pr.BASE_FEEDFORWARD_FILTER]:
                        drive.write(pr.POSITION_FEEDFORWARD, 0)
                    if drive.read(pr.POSITION_FEEDFORWARD, 2) != [0, pr.BASE_FEEDFORWARD_FILTER]:
                        raise RuntimeError('未确认恢复原 PA101/PA102')
                    result['feedforward_restored'] = True
                if torque_write_attempted:
                    actual = drive.read(34, 2)
                    if actual == list(torque_limits.values()):
                        drive.write(35, pr.SHORT_TORQUE_LIMITS[35])
                    elif actual != list(pr.SHORT_TORQUE_LIMITS.values()):
                        raise RuntimeError('停止后的限矩不符合试验或原始配置')
                    check_limits()
                    result['reverse_torque_restored'] = True
                stopped = pr.inspect(drive)
                gain, integral, speed = (stopped['pa'][a] for a in (9, 6, 5))
                feedback_filter = stopped['pa'][8]
                acceleration = stopped['pa'][40]
                stopped_pr_speed = stopped['pr'][4]
                if gain not in (position_gain, 80) or integral not in (150, speed_integral_ms) or speed not in (speed_gain, 300):
                    raise RuntimeError('停止后的环路参数与试验配置不符')
                if stopped_pr_speed not in (4, pr_speed):
                    raise RuntimeError('停止后的 Pr 给定与试验配置不符')
                if feedback_filter not in (pr.BASE_SPEED_FEEDBACK_FILTER, speed_feedback_filter):
                    raise RuntimeError('停止后的 PA8 与试验配置不符')
                if acceleration not in (pr.BASE_ACCELERATION_MS, acceleration_ms):
                    raise RuntimeError('停止后的 PA40 与试验配置不符')
                pr.require_configuration(stopped, staged=True, position_gain=gain, speed_integral_ms=integral,
                                         speed_gain=speed, pr_speed=stopped_pr_speed, speed_feedback_filter=feedback_filter,
                                         acceleration_ms=acceleration)
                position_filter = drive.read(pr.POSITION_FILTER)[0]
                if position_filter not in (pr.BASE_POSITION_FILTER, position_filter_word):
                    raise RuntimeError('停止后 PA19 与试验配置不符')
                if stopped['monitor']['mode'] == 0:
                    for address, actual, original in ((5, speed, 300),
                                                      (8, feedback_filter, pr.BASE_SPEED_FEEDBACK_FILTER),
                                                      (40, acceleration, pr.BASE_ACCELERATION_MS),
                                                      (pr.POSITION_FILTER, position_filter, pr.BASE_POSITION_FILTER),
                                                      (6, integral, 150), (9, gain, 80),
                                                      (pr.PR_SPEED, stopped_pr_speed, 4)):
                        if actual != original:
                            drive.write(address, original)
                elif (gain, integral, speed, feedback_filter, acceleration, position_filter, stopped_pr_speed) != (
                        80, 150, 300, pr.BASE_SPEED_FEEDBACK_FILTER, pr.BASE_ACCELERATION_MS, pr.BASE_POSITION_FILTER, 4):
                    raise RuntimeError('未恢复位置模式，不能恢复临时整定参数')
                pr.apply_profile(setup, log, result['restore'], restoring=True)
                if stopped['monitor']['mode'] == 0:
                    pr.soft_restart(setup, log, result.setdefault('restore_restart', {}), target_mode=1)
                    if result['restore_restart']['status'] != 'speed_mode_verified_after_soft_restart':
                        raise RuntimeError('未确认恢复原速度模式')
                check_limits()
            except Exception as exc:
                result['restore_error'] = str(exc)
                if result['status'] != 'stop_unverified_use_physical_emergency_stop':
                    result['status'] = 'pr_restore_unverified'
    return result
