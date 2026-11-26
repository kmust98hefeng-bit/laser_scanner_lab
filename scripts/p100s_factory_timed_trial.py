"""Run one supervised timed move within the recorded P100S acceptance."""
import json
import math
from pathlib import Path
import time

from p100s_internal_speed import (
    FACTORY_HOST_STOP_RPM,
    FACTORY_STILL_SPAN_COUNTS,
    FACTORY_TRIAL_RPM,
    encoder_phase,
    encoder_phase_delta,
    factory_encoder_rate,
    stop,
)
from p100s_jog import check_cancel, factory_pa_defaults, require_still, signed16


COUNTS_PER_MOTOR_TURN = 131072
DIRECTIONS = {1: "forward", -1: "reverse"}
INPUT_MAP = [1, 2, 3, 4, 0, 0]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _record_path(root, directory, value):
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("缺少转台验收记录路径")
    path = (root / value).resolve()
    if not path.is_relative_to((root / directory).resolve()) or not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"无效的转台验收记录：{value}")
    return path


def _read_registers(drive, registers):
    return {address: drive.read(address)[0] for address in registers}


def _require_idle(sample, enabled=False):
    require_still(sample)
    if sample["mode"] != 1 or sample["speed_command_raw"] != 0:
        raise RuntimeError("驱动器未处于零给定速度模式")
    if (enabled and not sample["outputs"] & 8) or (not enabled and sample["outputs"] != 18):
        raise RuntimeError("驱动器使能状态与预期不符")


def _encoder_span(samples):
    start = encoder_phase(samples[0]["encoder_words"])
    offsets = [encoder_phase_delta(start, encoder_phase(sample["encoder_words"])) for sample in samples]
    return max(offsets) - min(offsets)


def _stationary_samples(drive, on_sample=None, cancel_event=None):
    samples = []
    for _ in range(5):
        check_cancel(cancel_event)
        sample = drive.monitor()
        _require_idle(sample)
        samples.append(sample)
        if on_sample:
            on_sample(sample)
        time.sleep(.08)
    if _encoder_span(samples) > FACTORY_STILL_SPAN_COUNTS:
        raise RuntimeError("撤能后编码器反馈未停稳")
    return samples


def load_verified_trial(guard_path):
    """Return the current acceptance and live register baseline, or fail closed."""
    guard_path = Path(guard_path).resolve()
    root = guard_path.parent.parent
    try:
        guard = _read_json(guard_path)
        profile = guard["verified_pc_motion"]
        commissioning = guard["automatic_trial"]
        serial = profile["serial"]
        if (profile["date"] != "2026-11-13" or serial != {"port": "COM3", "baud": 9600, "format": "8N2"}
                or profile["reference_motor_rpm"] != [FACTORY_TRIAL_RPM, -FACTORY_TRIAL_RPM]
                or profile["planned_seconds_per_direction"] != 5.0
                or profile["host_stop_motor_rpm"] != FACTORY_HOST_STOP_RPM
                or profile["max_travel_motor_revolutions"] != 9
                or profile["zero_enable_max_offset_counts"] != {"forward": 32, "reverse": 80}
                or profile["stationary_last_three_span_counts"] != FACTORY_STILL_SPAN_COUNTS):
            raise RuntimeError("转台配置与已验收的试转条件不符")
        if 9600 not in commissioning["independent_link_loss_stop_verified_bauds"]:
            raise RuntimeError("缺少 9600 波特率的独立失联停机验证")
        site_records = {
            name: str(_record_path(root, "experiments", commissioning[name]))
            for name in ("protective_earth_record", "independent_link_loss_stop_record", "base_mount_record")
        }
        factory = factory_pa_defaults()
        panel = {address: factory[address] for address in (2, 5, 6, 7, 8, 21, 23, 34, 35, 40, 41, 42, 95)}
        panel.update({4: 1, 22: 3, 24: 100, 53: 0})
        if profile["drive_limits"] != {"pa23_motor_rpm": panel[23],
                                       "pa34_torque_percent": signed16(panel[34]),
                                       "pa35_torque_percent": signed16(panel[35])}:
            raise RuntimeError("转台限速或限矩与出厂读回值不符")
        recorded_panel = {str(address): value for address, value in panel.items()}
        for direction, name in DIRECTIONS.items():
            report = _read_json(_record_path(root, "results/turntable_modbus", profile[f"{name}_report"]))
            stage = report["stages"][name]
            motion = stage["motion"]
            if (report["port"] != serial["port"] or report["baud"] != serial["baud"]
                    or report["manual_site_ready"] is not True
                    or report["feedback_clock"] != "QueryPerformanceCounter"
                    or report["parameters_before"] != recorded_panel or report["parameters_after"] != recorded_panel
                    or report["host_speed_stop_rpm"] != profile["host_stop_motor_rpm"]
                    or report["max_travel_encoder_counts"] != profile["max_travel_motor_revolutions"] * COUNTS_PER_MOTOR_TURN
                    or report["zero_enable_offset_limit_counts"] != profile["zero_enable_max_offset_counts"][name]
                    or report["stationary_window_encoder_counts"] != profile["stationary_last_three_span_counts"]
                    or stage["requested_motor_rpm"] != direction * FACTORY_TRIAL_RPM
                    or not math.isclose(stage["seconds_until_stop_attempt"], 5.0, abs_tol=.01)
                    or not motion or stage["stop"]["confirmed"] is not True
                    or not any(row["speed_rpm"] * direction >= 1 for row in motion)
                    or any(row["alarm"] or max(abs(row["speed_rpm"]), abs(row["encoder_estimated_motor_rpm"]))
                           > FACTORY_HOST_STOP_RPM for row in motion)):
                raise RuntimeError(f"缺少 {name} 的有效五秒试转验收")
        snapshot = _read_json(_record_path(root, "results/turntable_modbus", profile["stopped_readback"]))
        snapshot_registers = {
            block["start"] + index: value
            for block in snapshot["blocks"] for index, value in enumerate(block["values"])
        }
        if (snapshot["status"] != "read_only_snapshot_complete" or snapshot["port"] != serial["port"]
                or snapshot["identity"] != [1, 96, 0] or snapshot["motion_commands"] != 0
                or snapshot["parameter_writes"] != 0
                or any(snapshot_registers.get(address) != value for address, value in panel.items())):
            raise RuntimeError("缺少验收后的独立停稳复读")
        _require_idle(snapshot["monitor_after"])
        return {**profile, "panel_registers": panel, "site_records": site_records}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("无法读取或核对转台验收资料") from exc


def _require_inputs_clear(drive):
    if (drive.read(0x100, 6) != INPUT_MAP or drive.read(0x10F, 5) != [0] * 5
            or drive.read(0x11E, 2) != [0, 0]):
        raise RuntimeError("驱动器物理、强制或虚拟输入与验收条件不符")


def _restore_panel(drive, panel, on_sample):
    _require_idle(drive.monitor())
    _require_inputs_clear(drive)
    current = _read_registers(drive, panel)
    if current not in ({**panel, 22: 1, 24: 0}, {**panel, 24: 0}):
        raise RuntimeError("停机后参数与已验收的面板恢复条件不符")
    if current[22] == 1:
        drive._write_verified(22, panel[22])
    if _read_registers(drive, (22, 24, 53)) != {22: 3, 24: 0, 53: 0}:
        raise RuntimeError("面板速度源未恢复，保持零给定")
    drive._write_verified(24, panel[24])
    restored = _read_registers(drive, panel)
    if restored != panel:
        raise RuntimeError("面板速度源恢复后读回不符")
    return restored, _stationary_samples(drive, on_sample)


def run_verified_trial(drive, log, profile, *, direction, seconds, cancel_event,
                       on_sample=None, check_only=False, observe_forward_zero=False):
    """Execute one manually authorized action on the worker-owned connection."""
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not .1 <= seconds <= profile["planned_seconds_per_direction"] <= 5):
        raise ValueError("单次试转时间须在 0.1–5 秒内")
    return _run_reference_envelope(drive, log, profile, direction=direction,
        seconds=seconds, cancel_event=cancel_event, on_sample=on_sample,
        check_only=check_only, observe_forward_zero=observe_forward_zero,
        max_counts=profile["max_travel_motor_revolutions"] * COUNTS_PER_MOTOR_TURN)


def _run_reference_envelope(drive, log, profile, *, direction, seconds, cancel_event,
                           max_counts, target_counts=None, on_sample=None,
                           check_only=False, observe_forward_zero=False,
                           require_sustained_progress=False):
    """Shared stop/qualification mechanics; callers must authorize their envelope.

    The original public entry remains limited to five seconds/nine motor turns.
    The separate revolution entry requires independent synchronized short-run
    evidence and an explicit full-circle protocol before calling this helper.
    """
    if type(direction) is not int or direction not in DIRECTIONS:
        raise ValueError("试转方向必须为正向或反向")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not .1 <= seconds <= 120 or not 0 < max_counts):
        raise ValueError("Invalid bounded motion envelope")
    if target_counts is not None and (check_only or not 0 < target_counts < max_counts):
        raise ValueError("Invalid revolution encoder target")
    if drive.temporary:
        raise ValueError("已验收试转使用标准寄存器地址")
    if observe_forward_zero and (direction != 1 or not check_only):
        raise ValueError("延长的正向零给定观察仅限零速检查")
    panel = profile["panel_registers"]
    name = DIRECTIONS[direction]
    rpm = direction * FACTORY_TRIAL_RPM
    motion_zero_limit = profile["zero_enable_max_offset_counts"][name]
    zero_limit = (profile["zero_enable_max_offset_counts"]["reverse"]
                  if observe_forward_zero else motion_zero_limit)
    offsets, motion_samples, stopping_samples = [], [], []
    result = {
        "status": "started", "requested_motor_rpm": 0 if check_only else rpm, "requested_seconds": seconds,
        "motion_trigger_attempted": False, "motion_observed_in_feedback": False,
        "zero_reference_encoder_offsets": offsets, "motion_samples": motion_samples,
        "stop_samples": stopping_samples, "site_records": profile["site_records"],
        "host_speed_stop_rpm": profile["host_stop_motor_rpm"], "max_travel_encoder_counts": max_counts,
        "zero_enable_offset_limit_counts": zero_limit, "stationary_window_encoder_counts": FACTORY_STILL_SPAN_COUNTS,
    }
    if observe_forward_zero:
        result.update(observation_only=True, forward_motion_zero_enable_limit_counts=motion_zero_limit)
    touched = False
    started = origin = None
    target_reached = False
    low_progress_since = None

    def publish(sample, phase):
        if on_sample:
            on_sample(sample, phase)

    def stopping(sample, phase):
        stopping_samples.append(sample)
        publish(sample, phase)

    def begin_reference():
        nonlocal started
        check_cancel(cancel_event)
        started = time.perf_counter()
        result["motion_trigger_attempted"] = True

    try:
        check_cancel(cancel_event)
        if drive.read(71, 3) != [1, 96, 0]:
            raise RuntimeError("串口读回与已验收的驱动器设置不符")
        _require_inputs_clear(drive)
        before = result["original_parameters"] = _read_registers(drive, panel)
        if before != panel:
            raise RuntimeError("当前驱动器参数与已验收的面板待机配置不符")
        baseline = result["baseline_samples"] = _stationary_samples(
            drive, lambda sample: publish(sample, "checking"), cancel_event)
        origin = encoder_phase(baseline[-1]["encoder_words"])
        check_cancel(cancel_event)
        touched = True
        drive.write(24, 0)
        check_cancel(cancel_event)
        drive.write(22, 1)
        staged = result["staged_parameters"] = _read_registers(drive, panel)
        if staged != {**panel, 22: 1, 24: 0}:
            raise RuntimeError("内部速度源或零给定读回不符")
        _require_inputs_clear(drive)
        _require_idle(drive.monitor())
        check_cancel(cancel_event)
        drive.write(53, 1)
        zero_samples = result["zero_reference_enable_samples"] = []
        minimum_samples = 10 if observe_forward_zero else 5
        maximum_samples = 10 if direction == -1 or observe_forward_zero else 5
        for _ in range(maximum_samples):
            check_cancel(cancel_event)
            sample = drive.monitor()
            offset = encoder_phase_delta(origin, encoder_phase(sample["encoder_words"]))
            zero_samples.append(sample)
            offsets.append(offset)
            publish(sample, "qualifying")
            _require_idle(sample, enabled=True)
            if observe_forward_zero and (sample["inputs"] or getattr(log, "error", None)):
                raise RuntimeError("零给定观察出现输入或日志异常")
            if abs(offset) > zero_limit:
                raise RuntimeError(f"零给定使能偏移 {offset:+d} 计数，超过本方向验收范围")
            if (len(offsets) >= minimum_samples
                    and max(offsets[-3:]) - min(offsets[-3:]) <= FACTORY_STILL_SPAN_COUNTS):
                break
            time.sleep(.1)
        else:
            raise RuntimeError("零给定编码器反馈未收敛")
        check_cancel(cancel_event)
        if check_only:
            result["status"] = "zero_reference_enable_and_stop_verified"
        else:
            previous = zero_samples[-1]["encoder_words"]
            total = offsets[-1]
            drive.write_factory_reference(rpm, before_write=begin_reference)
            previous_time = started
            while True:
                check_cancel(cancel_event)
                remaining = started + seconds - time.perf_counter()
                if remaining <= 0:
                    break
                if motion_samples and remaining <= .12:
                    time.sleep(min(remaining, .02))
                    continue
                sample = drive.monitor()
                stamp = time.perf_counter()
                phase = encoder_phase(sample["encoder_words"])
                total += encoder_phase_delta(encoder_phase(previous), phase)
                sample = {**sample, "elapsed_s": stamp - started, "encoder_offset": total,
                          "torque_percent": signed16(sample["raw"][7])}
                motion_samples.append(sample)
                estimate = factory_encoder_rate(previous, sample["encoder_words"], stamp - previous_time)
                sample["encoder_estimated_motor_rpm"] = estimate
                if sample["speed_rpm"] * direction >= 1:
                    result["motion_observed_in_feedback"] = True
                log.event("verified_factory_feedback", reference=rpm, **sample)
                publish(sample, "moving")
                if (sample["alarm"] or sample["mode"] != 1 or sample["inputs"] or not sample["outputs"] & 8
                        or getattr(log, "error", None)):
                    raise RuntimeError("试转反馈出现报警、模式、使能、输入或日志异常")
                if max(abs(estimate), abs(sample["speed_rpm"])) > profile["host_stop_motor_rpm"]:
                    raise RuntimeError("触发主机超速停机")
                if abs(total) >= max_counts or total * direction < -256 or sample["speed_rpm"] * direction < -3:
                    raise RuntimeError("试转反馈超出方向或行程保护范围")
                if stamp - started >= .8 and not result["motion_observed_in_feedback"]:
                    raise RuntimeError("试转未在预期时间内建立可测转速")
                if target_counts is not None or require_sustained_progress:
                    if stamp - started > .8 and abs(estimate) < 20:
                        if low_progress_since is None:
                            low_progress_since = stamp
                        if stamp - low_progress_since > .6:
                            raise RuntimeError("Continuous trial lost sustained encoder progress")
                    else:
                        low_progress_since = None
                    if target_counts is not None and total * direction >= target_counts:
                        target_reached = True
                        break
                previous, previous_time = sample["encoder_words"], stamp
                time.sleep(.02)
            if target_counts is not None and not target_reached:
                raise RuntimeError("Continuous trial deadline reached before encoder target")
            result["status"] = ("motor_motion_and_stop_verified" if result["motion_observed_in_feedback"]
                                else "stop_verified_but_no_motion_observed")
    except InterruptedError as exc:
        result.update(status="cancelled_before_motion", error=str(exc))
    except Exception as exc:
        result.update(status="failed", error=str(exc))
    finally:
        if touched:
            if started is not None:
                result["motion_interval_until_stop_attempt_s"] = time.perf_counter() - started
            try:
                result["cleanup_stop"] = stop(drive, log, stopping, verify_encoder=True)
                result["restored_parameters"], result["final_stopped"] = _restore_panel(
                    drive, panel, lambda sample: publish(sample, "stopping"))
            except Exception as exc:
                result["cleanup_error"] = str(exc)
                result["status"] = ("restore_failed_motor_disable_verified" if "cleanup_stop" in result
                                    else "stop_unverified_use_physical_emergency_stop")
            else:
                if motion_samples:
                    phases = [encoder_phase(motion_samples[-1]["encoder_words"])]
                    phases.extend(encoder_phase(sample["encoder_words"])
                                  for sample in (*stopping_samples, *result["final_stopped"]))
                    settled = motion_samples[-1]["encoder_offset"] + sum(
                        encoder_phase_delta(first, second) for first, second in zip(phases, phases[1:])
                    )
                    result["settled_net_encoder_counts"] = settled
                    if abs(settled) >= max_counts:
                        result.update(status="failed", error="停稳位置超出本次试转行程保护范围")
                elif result["status"] == "zero_reference_enable_and_stop_verified":
                    offset = encoder_phase_delta(origin, encoder_phase(result["final_stopped"][-1]["encoder_words"]))
                    result["zero_reference_stopped_offset"] = offset
                    if abs(offset) > zero_limit:
                        result.update(status="failed", error="零给定撤能后的净偏移超出本方向验收范围")
                if result["status"] == "cancelled_before_motion":
                    result["status"] = "cancelled_and_stop_verified"
        log.event("verified_factory_result", **result)
    if target_counts is not None:
        result.update(target_encoder_counts=target_counts, target_reached=target_reached,
                      envelope_kind='independently_gated_single_revolution_experiment')
    return result
