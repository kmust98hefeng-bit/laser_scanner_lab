"""Position configuration audit and motor-side completion checks for YX-P100S.

This module does not write registers. Output-table angles are deliberately not
derived from motor feedback: the reduction and rotary geometry need acceptance.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math
import time

from p100s_internal_speed import (FACTORY_HOST_STOP_RPM, FACTORY_STILL_SPAN_COUNTS,
                                  encoder_phase, encoder_phase_delta, factory_encoder_rate)
from p100s_jog import check_cancel, factory_pa_defaults


ENCODER_COUNTS_PER_TURN = 131072
PR_MODE, PR_DELAY, PR_TURNS, PR_PULSES, PR_SPEED = range(0x200, 0x205)
PR_TRIGGER = 0x112


def signed32(words):
    if len(words) != 2 or any(type(word) is not int or not 0 <= word <= 65535 for word in words):
        raise ValueError('位置监视必须是两个 uint16 寄存器')
    value = words[0] | words[1] << 16
    return (value + 2**31) % 2**32 - 2**31


def counter_delta(origin, current):
    return (current - origin + 2**31) % 2**32 - 2**31


@dataclass(frozen=True)
class RelativePositionPlan:
    command_pulses: int
    pulses_per_motor_turn: int = 10000
    motor_rpm: int = 100
    timeout_s: float = 5.
    motor_tolerance_counts: int = 130
    settle_s: float = .3

    def __post_init__(self):
        if (type(self.command_pulses) is not int or not 1 <= abs(self.command_pulses) <= 10000
                or self.pulses_per_motor_turn != 10000 or self.motor_rpm != 100
                or self.timeout_s != 5. or self.motor_tolerance_counts != 130 or self.settle_s != .3):
            raise ValueError('当前位置计划仅支持每转 10000 脉冲、100 电机 rpm、单次不超过一电机转')

    @property
    def target_encoder_counts(self):
        return self.command_pulses * ENCODER_COUNTS_PER_TURN / self.pulses_per_motor_turn

    def describe(self):
        return {**asdict(self), 'motor_revolutions': self.command_pulses / self.pulses_per_motor_turn,
                'target_encoder_counts': self.target_encoder_counts, 'table_angle_deg': None}


def inspect_position_configuration(drive, *, cancel_event=None, on_sample=None):
    """Read a consistent disabled baseline; collect actionable mismatches without writes."""
    check_cancel(cancel_event)
    fingerprint = drive.read(71, 3)
    if fingerprint != [1, 96, 0]:
        raise RuntimeError('驱动器通信配置与当前转台不符')
    addresses = (2, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24,
                 34, 35, 40, 41, 42, 53, 55, 57, 95, 100)
    pa = {}
    for address in addresses:
        check_cancel(cancel_event)
        pa[address] = drive.read(address)[0]
    pr = drive.read(0x200, 26)
    inputs = drive.read(0x100, 6)
    forced = drive.read(0x10f, 5)
    virtual = drive.read(0x11e, 2)
    outputs = drive.read(0x114, 5)
    samples = []
    for _ in range(3):
        check_cancel(cancel_event)
        sample = drive.monitor()
        samples.append(sample)
        if on_sample:
            on_sample(sample, 'position_readback')
        time.sleep(.08)
    issues = []
    factory = factory_pa_defaults()
    expected = {key: factory[key] for key in (2, 5, 6, 7, 8, 9, 11, 19, 23, 34, 35, 40, 41, 42, 95, 100)}
    expected.update({15: 0, 16: 130, 18: 0, 53: 0, 55: 0, 57: 0})
    for address, value in expected.items():
        if pa[address] != value:
            issues.append(f'PA{address}={pa[address]}，位置基线要求 {value}')
    if inputs != [1, 2, 3, 4, 0, 0] or forced != [0] * 5 or virtual != [0, 0]:
        issues.append('物理、强制或虚拟输入与已知空闲配置不符')
    if outputs != [18, 3, 5, 8, 18]:
        issues.append('输出功能映射不同，无法可靠解释使能及到位信号')
    if len(pr) != 26 or any(pr[2::3]) or any(pr[3::3]):
        issues.append('内部位置槽含非零圈数或脉冲；须先核对已有定位程序')
    if pa[14] not in (0, 3):
        issues.append(f'PA14={pa[14]}，位置源不属于已知外部／内部位置配置')
    if (pa[4], pa[22], pa[24]) not in ((1, 3, 100), (0, 0, 0), (0, 0, 100)):
        issues.append('模式或速度源不属于已知的撤能待机配置')
    if any(sample['alarm'] or sample['speed_rpm'] or sample['inputs'] or sample['outputs'] & 8 for sample in samples):
        issues.append('未确认撤能、零速、无报警与输入空闲')
    if any(sample['mode'] != pa[4] for sample in samples):
        issues.append('实际控制模式与 PA4 不一致')
    origin = encoder_phase(samples[0]['encoder_words'])
    offsets = [encoder_phase_delta(origin, encoder_phase(sample['encoder_words'])) for sample in samples]
    if max(offsets) - min(offsets) > FACTORY_STILL_SPAN_COUNTS:
        issues.append('编码器反馈未停稳')
    if any(abs(signed32(sample['raw'][5:7])) > 32 for sample in samples):
        issues.append('残留位置误差超过 32 电机计数，不能直接使能')
    changed = [address for address in (4, 11, 14, 23, 34, 35, 53) if drive.read(address)[0] != pa[address]]
    if changed or drive.read(0x200, 26) != pr:
        issues.append('检查期间参数发生变化，请停机后重新读取')
    # This is a configuration explanation, not a live assertion that the drive
    # can accept another edge. Do not remap physical outputs for diagnostics.
    prerequisite = 'ZSPD' if pr[1] == 0 else 'CMDOK'
    trigger_diagnostics = dict(incremental_mode=pr[0] == 1, completion_delay_ms=pr[1],
                               reacceptance_condition=prerequisite,
                               condition_verified=False,
                               message=f'P4-1={pr[1]} ms，再触发条件为 {prerequisite}；本次只读检查未验证触发就绪')
    return dict(status='position_configuration_read', parameter_writes=0, motion_commands=0,
                fingerprint=fingerprint, pa=pa, pr=pr, input_map=inputs, forced_inputs=forced,
                virtual_inputs=virtual, output_map=outputs, samples=samples, issues=issues,
                baseline_compatible=not issues, active_mode=pa[4], internal_position_source=pa[14] == 3,
                pulses_per_motor_turn=pa[11] or None, encoder_counts_per_motor_turn=ENCODER_COUNTS_PER_TURN,
                position_motion_accepted=False, table_angle_deg=None,
                trigger_diagnostics=trigger_diagnostics)


class PositionCompletion:
    """Require command endpoint, following error, motion feedback and a settled window.

    Feed high-resolution monotonic timestamps taken immediately after each full
    monitor read. An idle/COIN bit alone never completes a move.
    """
    def __init__(self, plan, baseline, timestamp):
        if (not math.isfinite(timestamp) or baseline['alarm'] or baseline['mode'] != 0
                or baseline['speed_rpm'] or baseline['inputs'] or not baseline['outputs'] & 8
                or abs(signed32(baseline['raw'][5:7])) > 32):
            raise ValueError('位置跟踪起点必须为已使能、零速、无报警且无残留目标的状态')
        encoder_phase(baseline['encoder_words'])
        self.plan = plan
        self.command_origin = signed32(baseline['raw'][3:5])
        self.position_origin = signed32(baseline['raw'][1:3])
        self.previous = baseline['encoder_words']
        self.started = self.previous_time = timestamp
        self.total = 0
        self.window = deque(maxlen=64)

    def observe(self, sample, timestamp):
        elapsed, gap = timestamp - self.started, timestamp - self.previous_time
        if not math.isfinite(timestamp) or elapsed > self.plan.timeout_s:
            raise RuntimeError('位置到位超时')
        rate = factory_encoder_rate(self.previous, sample['encoder_words'], gap)
        self.total += encoder_phase_delta(encoder_phase(self.previous), encoder_phase(sample['encoder_words']))
        self.previous, self.previous_time = sample['encoder_words'], timestamp
        command = counter_delta(self.command_origin, signed32(sample['raw'][3:5]))
        feedback = counter_delta(self.position_origin, signed32(sample['raw'][1:3]))
        error = signed32(sample['raw'][5:7])
        direction = 1 if self.plan.command_pulses > 0 else -1
        target = self.plan.target_encoder_counts
        if (sample['alarm'] or sample['mode'] != 0 or sample['inputs'] or not sample['outputs'] & 8):
            raise RuntimeError('位置运动出现报警、模式、输入或使能异常')
        if max(abs(rate), abs(sample['speed_rpm'])) > FACTORY_HOST_STOP_RPM:
            raise RuntimeError('位置运动触发主机超速停机')
        if (direction * self.total < -256 or direction * self.total > abs(target) + 512
                or direction * command < -2 or direction * command > abs(target) + 2):
            raise RuntimeError('位置运动超出目标行程或方向')
        tolerance = self.plan.motor_tolerance_counts
        at_target = (abs(command - target) <= 2 and abs(self.total - target) <= tolerance
                     and abs(feedback - target) <= tolerance and abs(error) <= tolerance
                     and direction * self.total > 0 and direction * feedback > 0
                     and sample['speed_rpm'] == 0 and bool(sample['outputs'] & 4))
        if at_target:
            self.window.append((timestamp, self.total))
            if max(row[1] for row in self.window) - min(row[1] for row in self.window) > FACTORY_STILL_SPAN_COUNTS:
                self.window.clear()
                self.window.append((timestamp, self.total))
        else:
            self.window.clear()
        settled = (len(self.window) >= 3 and self.window[-1][0] - self.window[0][0] >= self.plan.settle_s)
        return dict(elapsed_s=elapsed, command_delta_counts=command, position_delta_counts=feedback,
                    encoder_delta_counts=self.total, following_error_counts=error,
                    encoder_estimated_motor_rpm=rate, motor_target_reached=settled,
                    table_target_reached=None)
