"""Select the observed P100S control modes while the drive stays disabled."""
import struct
import time

from p100s_factory_timed_trial import _encoder_span, _read_registers, _require_inputs_clear
from p100s_internal_speed import FACTORY_STILL_SPAN_COUNTS
from p100s_jog import check_cancel, crc16, require_still


DISABLED_OUTPUTS = {0: 22, 1: 18}
DRIVE_FINGERPRINT = [1, 96, 0]


def verified_control_mode_baselines(profile):
    panel = profile["panel_registers"]
    position = {**panel, 4: 0, 22: 0, 24: 0}
    return {0: (position, {**position, 24: panel[24]}), 1: (panel,)}


def _require_disabled(sample, mode=None):
    require_still(sample)
    actual_mode = sample["mode"]
    if (actual_mode not in DISABLED_OUTPUTS or sample["outputs"] != DISABLED_OUTPUTS[actual_mode]
            or sample["speed_command_raw"] != 0):
        raise RuntimeError("驱动器未处于已知的撤能、零给定状态")
    if mode is not None and actual_mode != mode:
        raise RuntimeError(f"驱动器实际模式为 {actual_mode}，预期为 {mode}")


def _require_inactive_inputs(drive, position_source=0):
    _require_inputs_clear(drive)
    if _read_registers(drive, (14, 53)) != {14: position_source, 53: 0}:
        raise RuntimeError("位置指令源或撤能参数与已知配置不符")


def inspect_verified_control_idle(drive, profile):
    """Independently confirm a known disabled state without writing registers."""
    if drive.read(71, 3) != DRIVE_FINGERPRINT:
        raise RuntimeError("串口读回与已验收的驱动器设置不符")
    baselines = verified_control_mode_baselines(profile)
    parameters = _read_registers(drive, profile["panel_registers"])
    mode = parameters[4]
    if parameters not in baselines.get(mode, ()):
        raise RuntimeError("当前参数与已知的撤能待机配置不符")
    _require_inactive_inputs(drive)
    samples = []
    for index in range(3):
        if index:
            time.sleep(.08)
        sample = drive.monitor()
        _require_disabled(sample, mode)
        samples.append(sample)
    if _encoder_span(samples) > FACTORY_STILL_SPAN_COUNTS or _read_registers(drive, parameters) != parameters:
        raise RuntimeError("编码器或控制参数在复核期间发生变化")
    _require_inactive_inputs(drive)
    return {"actual_mode": mode, "parameters": parameters, "stationary_samples": samples}


def configure_verified_control_mode(drive, log, profile, *, target_mode, cancel_event, on_sample=None,
                                    internal_position_source=False):
    """Configure PA4 with all motion/enable inputs clear and verify the actual mode.

    The explicit internal-position option stages PA14 before a single restart,
    requires all Pr displacements to remain zero, and restores PA14=0 before
    activating speed mode. It is not dispatched by the normal GUI mode selector
    and does not itself establish that the live position source accepts motion.
    """
    if type(target_mode) is not int or target_mode not in DISABLED_OUTPUTS:
        raise ValueError("控制模式只能选择位置模式或速度模式")
    if type(internal_position_source) is not bool:
        raise ValueError('内部位置源切换必须明确指定')
    if drive.temporary:
        raise ValueError("模式切换使用标准寄存器地址")
    baselines = verified_control_mode_baselines(profile)
    target = baselines[target_mode][0]
    if internal_position_source:
        baselines = {mode: tuple({**baseline, 14: source} for baseline in values
                                 for source in ((0, 3) if mode == 0 else (0,)))
                     for mode, values in baselines.items()}
        target = {**target, 14: 3 if target_mode == 0 else 0}
    position_slots = None
    writes = []
    disabled_samples = []
    result = {
        "status": "started",
        "requested_mode": target_mode,
        "parameter_writes_attempted": writes,
        "restart_attempted": False,
        "motion_commands": 0,
        "cancelled": False,
        "internal_position_source_requested": internal_position_source,
        # PA14 readback is not independent evidence of its live routing.
        "position_source_activation_verified": False,
    }

    def publish(sample, phase, mode=None):
        result["actual_mode"] = sample["mode"]
        if on_sample:
            on_sample(sample, phase)
        _require_disabled(sample, mode)
        if internal_position_source:
            from p100s_position import signed32
            if len(sample.get('raw', [])) < 7 or abs(signed32(sample['raw'][5:7])) > 32:
                raise RuntimeError('内部位置源切换前后必须确认无残留位置目标')
        disabled_samples.append(sample)
        if _encoder_span(disabled_samples) > FACTORY_STILL_SPAN_COUNTS:
            raise RuntimeError("撤能期间编码器变化超过停稳范围")

    def stationary_samples(key, phase, mode):
        samples = result[key] = []
        for index in range(5):
            if index:
                time.sleep(.08)
            check_cancel(cancel_event)
            sample = drive.monitor()
            samples.append(sample)
            publish(sample, phase, mode)

    def check_registers(expected):
        actual = _read_registers(drive, expected)
        if actual != expected:
            raise RuntimeError("模式切换参数读回与预期不符")
        return actual

    def check_inputs(expected):
        _require_inactive_inputs(drive, expected.get(14, 0))
        if internal_position_source:
            if drive.read(0x200, 26) != position_slots:
                raise RuntimeError('内部位置槽在模式切换期间发生变化')
            if drive.read(0x114, 5) != [18, 3, 5, 8, 18]:
                raise RuntimeError('输出映射与已知停机状态不符')

    def prepare_write(expected, phase, mode):
        check_registers(expected)
        check_inputs(expected)
        publish(drive.monitor(), phase, mode)
        check_cancel(cancel_event)
        if getattr(log, "error", None):
            raise RuntimeError("写入日志失败")

    def write_parameter(address, value, expected, mode):
        prepare_write(expected, "switching", mode)
        writes.append((address, value))
        drive._write_verified(address, value)
        expected[address] = value

    def restart(expected, old_mode):
        prepare_write(expected, "restarting", old_mode)
        if drive.read(60) != [0]:
            raise RuntimeError("PA60 未处于空闲状态")
        check_cancel(cancel_event)
        request = struct.pack(">BBHH", 1, 6, 60, 1)
        request += struct.pack("<H", crc16(request))
        writes.append((60, 1))
        result["restart_attempted"] = True
        try:
            result["restart_ack_matched"] = drive.exchange(request) == request
        except (OSError, RuntimeError) as exc:
            # The reset can interrupt its own reply. Verify the new mode by independent reads.
            result["restart_ack_error"] = str(exc)

        deadline = time.monotonic() + 15
        observations = result["restart_observations"] = []
        while time.monotonic() < deadline:
            check_cancel(cancel_event)
            try:
                fingerprint = drive.read(71, 3)
                sample = drive.monitor()
            except (OSError, RuntimeError) as exc:
                observations.append({"error": str(exc)})
            else:
                if fingerprint != DRIVE_FINGERPRINT:
                    raise RuntimeError("重启后驱动器身份读回不符")
                observations.append(sample)
                publish(sample, "restarting")
                if sample["mode"] == target_mode:
                    if drive.read(60) != [0]:
                        raise RuntimeError("重启后 PA60 未恢复空闲")
                    check_registers(expected)
                    return
            time.sleep(.2)
        raise RuntimeError("一次重启后未能确认请求的驱动器模式")

    try:
        check_cancel(cancel_event)
        if drive.read(71, 3) != DRIVE_FINGERPRINT:
            raise RuntimeError("串口读回与已验收的驱动器设置不符")
        original = result["original_parameters"] = _read_registers(drive, target)
        old_mode = original[4]
        if original not in baselines.get(old_mode, ()):
            raise RuntimeError("当前驱动器参数与已知的撤能待机配置不符")
        if internal_position_source:
            position_slots = result['position_slots_before'] = drive.read(0x200, 26)
            if (len(position_slots) != 26 or any(position_slots[2::3]) or any(position_slots[3::3])
                    or position_slots[0] not in (0, 1) or not 0 <= position_slots[1] <= 200
                    or any(not 0 <= value <= 5000 for value in position_slots[4::3])):
                raise RuntimeError('内部位置源切换要求所有位置槽位移为零且参数有效')
        check_inputs(original)
        stationary_samples("baseline_samples", "checking", old_mode)
        check_cancel(cancel_event)
        if old_mode == target_mode and not internal_position_source:
            check_inputs(original)
            result["final_parameters"] = check_registers(original)
        else:
            expected = original.copy()
            if expected[24] != 0:
                write_parameter(24, 0, expected, old_mode)
            if internal_position_source and expected[14] != target[14]:
                # Stage the routing while disabled, before any mode activation.
                # Restoration likewise clears the dormant source before reboot.
                write_parameter(14, target[14], expected, old_mode)
            if target_mode == 1:
                # Establish panel source with PA24 still zero before activating speed mode.
                write_parameter(22, target[22], expected, old_mode)
            write_parameter(4, target_mode, expected, old_mode)
            sample = drive.monitor()
            publish(sample, "switching")
            if sample["mode"] == old_mode or internal_position_source:
                restart(expected, sample['mode'])
            # Keep the existing panel source until the live speed mode has ended.
            stationary_samples("switched_samples", "switching", target_mode)
            if target_mode == 0:
                write_parameter(22, target[22], expected, target_mode)
            else:
                write_parameter(24, target[24], expected, target_mode)
            stationary_samples("final_samples", "switching", target_mode)
            check_inputs(target)
            result["final_parameters"] = check_registers(target)
        check_cancel(cancel_event)
        result["status"] = "verified_control_mode_configured"
    except (OSError, RuntimeError) as exc:
        result["cancelled"] = isinstance(exc, InterruptedError)
        result["status"] = ("control_mode_configuration_unverified" if writes
                            else "control_mode_configuration_failed")
        result["error"] = str(exc)

    log.event("verified_control_mode_result", **result)
    return result
