"""Offline comparison of recorded Pr trials; never opens a hardware interface."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import uuid


ROOT = Path(__file__).resolve().parents[1]


def signed(value, bits):
    return (value + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))


def analyze(path, prior):
    data = json.loads(path.read_text(encoding="utf-8"))
    motion = data["motion"]
    samples = motion["samples"]
    journal_path = path.with_suffix(".jsonl")
    journal = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    recorded = [row for row in journal if row["kind"] == "pr_finite_feedback"]
    if len(recorded) != len(samples):
        raise ValueError(f"Feedback count mismatch: {path.name}")
    for sample, row in zip(samples, recorded):
        for key in ("raw", "elapsed_s", "encoder_delta", "command_delta_counts"):
            if sample[key] != row[key]:
                raise ValueError(f"Journal mismatch: {path.name}: {key}")
    cap_words = motion.get("torque_limit_words")
    if cap_words:
        direction_address = "34" if motion["step_pulses"] > 0 else "35"
        cap = abs(signed(cap_words[direction_address], 16))
        cap_source = "motion.torque_limit_words"
    else:
        cap = prior[path.name]["cap_from_validated_prerun_serial_pct"]
        cap_source = "prior raw-serial audit (explicit source below)"
    pa = motion["before"]["pa"]
    end = samples[-1]
    tail = [s for s in samples if s["elapsed_s"] >= end["elapsed_s"] - 1]
    torque = lambda s: signed(s["raw"][7], 16)
    error = lambda s: signed(s["raw"][5] | s["raw"][6] << 16, 32)
    saturated_tail = []
    for sample in reversed(samples):
        if abs(torque(sample)) < cap:
            break
        saturated_tail.append(sample)
    err = motion.get("trial_error", "")
    outcome = ("completed" if motion["status"] == "finite_displacement_verified_in_motor_feedback"
               else "timeout" if "within 5 seconds" in err else "trajectory_guard"
               if "trajectory" in err else "feedback_guard")
    return {
        "source": str(path.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "journal_sha256": hashlib.sha256(journal_path.read_bytes()).hexdigest(),
        "feedback_matches_journal": True,
        "outcome": outcome, "trial_error": err,
        "pa5": pa["5"], "pa6": pa["6"], "pa9": pa["9"],
        "pa19": motion.get("position_filter_word", prior.get(path.name, {}).get("filter_word")),
        "pr_speed_rpm": motion["pr_speed_rpm"],
        "step_pulses": motion["step_pulses"],
        "start_encoder_count": sum(v << (16 * i) for i, v in enumerate(motion["before"]["monitor"]["encoder_words"])),
        "cap_percent": cap, "cap_source": cap_source,
        "target_counts": motion["target_encoder_delta"],
        "last_command_counts": end["command_delta_counts"],
        "last_encoder_delta": end["encoder_delta"], "last_error_counts": error(end),
        "elapsed_s": end["elapsed_s"], "last_torque_percent": torque(end),
        "final_saturated_sample_span_s": (saturated_tail[0]["elapsed_s"] - saturated_tail[-1]["elapsed_s"] if saturated_tail else 0),
        "last_second": {
            "sample_count": len(tail),
            "observed_span_s": tail[-1]["elapsed_s"] - tail[0]["elapsed_s"],
            "encoder_span_counts": max(s["encoder_delta"] for s in tail) - min(s["encoder_delta"] for s in tail),
            "encoder_net_counts": tail[-1]["encoder_delta"] - tail[0]["encoder_delta"],
            "error_first_last": [error(tail[0]), error(tail[-1])],
            "torque_range_percent": [min(map(torque, tail)), max(map(torque, tail))],
            "displayed_speeds_rpm": sorted(set(s["speed_rpm"] for s in tail)),
        },
        "all_samples_alarm_free": all(s["alarm"] == 0 for s in samples),
        "all_samples_enable_output_active": all(s["outputs"] & 8 for s in samples),
    }


def main():
    folder = ROOT / "results" / "turntable_stability"
    audit = folder / "20261107_172611_f54cc2a0_loaded_pr_torque_speed_audit.json"
    prior = {Path(r["report"]).name: r for r in json.loads(audit.read_text(encoding="utf-8"))["runs"]}
    paths = [p for p in sorted(folder.glob("20261107_*_optical_pr_probe.json"))
             if "20261107_161631" <= p.name <= "20261107_173125"]
    rows, not_started = [], []
    for path in paths:
        motion = json.loads(path.read_text(encoding="utf-8"))["motion"]
        if motion.get("status") == "not_started" and not motion.get("enable_sent") and not motion.get("trigger_sent"):
            not_started.append(str(path.relative_to(ROOT)))
        else:
            rows.append(analyze(path, prior))
    report = {
        "kind": "offline_reanalysis_no_hardware_access", "prior_cap_audit": str(audit.relative_to(ROOT)),
        "limitations": ["Different start positions and loading histories; not a randomized paired experiment.",
                        "Sample spans do not certify intersample behavior or actual shaft torque.",
                        "Feedback-guard outcomes do not establish true instantaneous overspeed.",
                        "PA19 fallback comes from the prior audit; no new hardware read."],
        "run_count": len(rows), "not_started_reports": not_started, "runs": rows,
    }
    key = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    output = folder / (key + "_stall_evidence.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)
    for row in rows:
        if row["outcome"] == "timeout":
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
