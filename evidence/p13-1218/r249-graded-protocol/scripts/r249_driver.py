#!/usr/bin/env python3
"""R249 four unwrapped fresh-process arms on window A."""

import fcntl
import importlib.util
import json
import os
import re
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r249_r245_base", SCRIPT_DIR / "r245_driver.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
r236 = base.r236
r244 = base.r244

ROOT = Path(os.environ.get("R249_RUN_ROOT", "/var/tmp/r249-runs"))
ORIGINAL_RUNNER = SCRIPT_DIR / "prompt_override_runner.py"
IDLE_RUNNER = SCRIPT_DIR / "r249_idle_runner.py"
BANKED_FILE = Path(
    os.environ.get("R249_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
BANK_LOW_MS = 131.9404
BANK_HIGH_MS = 138.8661
GRADE_LINE_MS = 127.2232
EXPECTED_PAIRED_GAIN_MS = 13.0
LOCK_PATH = Path("/var/tmp/gpu.lock.1")

r236.ROOT = ROOT
r244.ROOT = ROOT
base.ROOT = ROOT
r236.BANKED_FILE = BANKED_FILE
r244.BANKED_FILE = BANKED_FILE
r236.WRAPPER = ORIGINAL_RUNNER
r244.WRAPPER = ORIGINAL_RUNNER
r236.CAP_S = 120.0
r236.ARM_BOUND_S = 120.0


def arm_specs():
    specs = [
        {
            "label": "B2-control-window-A-phi4-mini",
            "arm_id": "B2",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 2,
            "idle_seconds": 0,
            "runner": str(ORIGINAL_RUNNER),
        },
        {
            "label": "B3-control-window-A-phi4-mini",
            "arm_id": "B3",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 22,
            "steady_required": 21,
            "discarded": False,
            "window": "A",
            "round": 3,
            "idle_seconds": 0,
            "runner": str(ORIGINAL_RUNNER),
        },
        {
            "label": "B4-control-window-A-phi4-mini",
            "arm_id": "B4",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 4,
            "idle_seconds": 60,
            "runner": str(IDLE_RUNNER),
        },
        {
            "label": "B5-candidate-window-A-phi4-mini",
            "arm_id": "B5",
            "arm": "candidate",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 5,
            "idle_seconds": 0,
            "runner": str(ORIGINAL_RUNNER),
        },
    ]
    r244.LABEL_WINDOW.clear()
    r244.LABEL_WINDOW.update({item["label"]: "A" for item in specs})
    return specs


SPECS = arm_specs()
IDLE_BY_LABEL = {item["label"]: item["idle_seconds"] for item in SPECS}
ARM_BY_LABEL = {item["label"]: item["arm_id"] for item in SPECS}
r236.arm_specs = lambda: [dict(item) for item in SPECS]
r244.arm_specs = r236.arm_specs
base_r244_env = r236.base_env


def base_env(config, face, label, reps):
    env = base_r244_env(config, face, label, reps)
    env.update(
        {
            "R249_IDLE_S": str(IDLE_BY_LABEL.get(label, 0)),
            "R249_ARM_ID": ARM_BY_LABEL.get(label, "UNKNOWN"),
            "R249_REGION": "A",
        }
    )
    return env


r236.base_env = base_env
original_r244_command_for = r236.command_for


def command_for(spec):
    resolved = original_r244_command_for(spec)
    runner = Path(spec.get("runner", str(ORIGINAL_RUNNER)))
    resolved["command"][1] = str(runner)
    resolved["runner"] = str(runner)
    resolved["runner_md5"] = r236.md5_file(runner)
    return resolved


r236.command_for = command_for


def poll_settled(phase, pre_stop_free):
    previous = None
    equal_samples = 0
    snapshot = None
    for sample in range(1, 51):
        snapshot = r236.device_snapshot()
        free = snapshot.get("free_bytes")
        r236.log(
            f"R249-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r236.log(
        f"R249-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


original_r245_invoke = r236.invoke


def invoke(spec, order_index):
    record = original_r245_invoke(spec, order_index)
    label = spec["label"]
    log_path = ROOT / f"{label}.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    reps = []
    output_gate = None
    for line in text.splitlines():
        if line.startswith("R70-REP "):
            try:
                item = json.loads(line.split(" ", 1)[1])
            except (json.JSONDecodeError, IndexError):
                continue
            phase = item.get("phase_ms") or {}
            wall = item.get("wall_ms")
            closure = None
            if isinstance(wall, (int, float)) and all(
                isinstance(phase.get(key), (int, float))
                for key in (
                    "prompt_build_ms",
                    "first_decode_enqueue_ms",
                    "first_token_sync_ms",
                )
            ):
                closure = (
                    wall
                    - phase["prompt_build_ms"]
                    - phase["first_decode_enqueue_ms"]
                    - phase["first_token_sync_ms"]
                )
            reps.append(
                {
                    "rep": item.get("rep"),
                    "cold": item.get("rep") == 0,
                    "error": item.get("error"),
                    "region": "A",
                    "window": "A",
                    "arm_id": spec["arm_id"],
                    "wall_ms": wall,
                    "cache_peak": item.get("cache_peak"),
                    "effective_cap": item.get("effective_cap"),
                    "hits": item.get("hits"),
                    "inserts": item.get("inserts"),
                    "evictions": item.get("evictions"),
                    "resident_entries": item.get("resident_entries"),
                    "non_cache_active_bytes": item.get("non_cache_active_bytes"),
                    "stream_sha": item.get("stream_sha"),
                    "phase_ms": phase,
                    "closure_residual_ms": closure,
                }
            )
        elif line.startswith("R70-OUTPUT "):
            try:
                output_gate = json.loads(line.split(" ", 1)[1])
            except (json.JSONDecodeError, IndexError):
                pass
    algorithm_ids = sorted(
        set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text))
    )
    runner = Path(spec["runner"])
    runner_md5 = r236.md5_file(runner)
    closures = [
        item["closure_residual_ms"]
        for item in reps
        if isinstance(item.get("closure_residual_ms"), (int, float))
    ]
    record.update(
        {
            "arm_id": spec["arm_id"],
            "region": "A",
            "window": "A",
            "driver": str(base.PROBES["A"]),
            "driver_md5": DRIVER_MD5,
            "runner": str(runner),
            "runner_md5": runner_md5,
            "idle_seconds": spec["idle_seconds"],
            "algorithm_ids": algorithm_ids,
            "per_rep": reps,
            "output_gate": output_gate,
            "phase_closure_median_ms": (
                statistics.median(closures) if closures else None
            ),
        }
    )
    full = {
        "arm_id": spec["arm_id"],
        "label": label,
        "region": "A",
        "window": "A",
        "wheel_md5": record.get("wheel_md5"),
        "driver_md5": DRIVER_MD5,
        "runner": str(runner),
        "runner_md5": runner_md5,
        "idle_seconds": spec["idle_seconds"],
        "algorithm_ids": algorithm_ids,
        "reps": reps,
        "output_gate": output_gate,
        "identity": record.get("identity"),
        "rc": record.get("rc"),
        "complete": record.get("complete_arm"),
        "valid": not record.get("failed_arm"),
    }
    (ROOT / label / "r249-full.json").write_text(
        json.dumps(full, indent=2, sort_keys=True) + "\n"
    )
    settled_error = None
    try:
        settled = poll_settled(
            label + "-teardown", record.get("device_pre_arm", {}).get("free_bytes")
        )
    except Exception as exc:  # noqa: BLE001
        settled = {}
        settled_error = f"{type(exc).__name__}: {exc}"
        record["failed_arm"] = True
        record["complete_arm"] = False
    record["device_settled"] = settled
    record["settled_error"] = settled_error
    record["result_sha256"] = r236.result_digest(record)
    for path in (
        ROOT / label / f"{spec['face']}-unprofiled.json",
        Path(record["result_path"]),
    ):
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    r236.log(
        f"R249-ARM-SUMMARY {json.dumps({'arm_id': spec['arm_id'], 'rc': record.get('rc'), 'median_ms': record.get('median_ms'), 'spread_ms': record.get('spread_ms'), 'outlier_count': record.get('outlier_count'), 'runner_md5': runner_md5, 'algorithm_ids': algorithm_ids, 'phase_closure_median_ms': record.get('phase_closure_median_ms'), 'settled_error': settled_error}, sort_keys=True)}"
    )
    return record


r236.invoke = invoke


def answer_bad(item):
    identity = item.get("identity", {})
    checks = identity.get("checks", {})
    return (
        identity.get("status") != "MATCH"
        or item.get("logits_sha256") != EXPECTED_LOGITS
        or item.get("stream_sha") != EXPECTED_STREAM_8
        or checks.get("stream_1") != EXPECTED_STREAM_1
        or checks.get("logits") is not True
        or checks.get("tokens_8") is not True
    )


def evaluate(runs):
    by_id = {item.get("arm_id"): item for item in runs}
    reads = {
        label: {"condition_met": False, "outcome": "NOT_EVALUATED"}
        for label in "abcdef"
    }
    result = {
        "status": "NOT_EVALUATED",
        "reads": reads,
        "failed_arms": [],
        "answer_check_fail_arms": [],
    }
    failed = [
        arm
        for arm, item in by_id.items()
        if item.get("failed_arm")
        or not item.get("complete_arm")
        or item.get("rc") != 0
        or item.get("death_list")
    ]
    answer_failures = [arm for arm, item in by_id.items() if answer_bad(item)]
    result["failed_arms"] = failed
    result["answer_check_fail_arms"] = answer_failures
    reads["e"] = {
        "condition_met": bool(answer_failures),
        "outcome": "ARM_WALL_NOT_RUN" if answer_failures else "NOT_MET",
    }
    reads["f"] = {
        "condition_met": bool(failed),
        "outcome": "MACHINE_TIME_SPENT" if failed else "NOT_MET",
    }
    if set(by_id) != {"B2", "B3", "B4", "B5"} or failed or answer_failures:
        if failed or answer_failures:
            result["status"] = "EVALUATED_WITH_ARM_FAILURE"
        return result
    medians = {arm: by_id[arm].get("median_ms") for arm in by_id}
    if not all(isinstance(value, (int, float)) for value in medians.values()):
        return result
    b2, b3, b4, b5 = (medians[arm] for arm in ("B2", "B3", "B4", "B5"))
    read_a = BANK_LOW_MS <= b2 <= BANK_HIGH_MS
    ratio = b3 / b2 if b2 else None
    read_b = ratio is not None and (ratio >= 1.05 or ratio <= 1.02)
    read_c = abs(b4 - b2) / b2 > 0.03 if b2 else False
    paired_gain = b2 - b5
    grade_met = b5 <= GRADE_LINE_MS
    if ratio is not None and ratio >= 1.05:
        read_b_outcome = "PLATEAU_REPRODUCES_FRESH_PROCESSES"
    elif ratio is not None and ratio <= 1.02:
        read_b_outcome = "SESSION_LEVEL_ACCUMULATION"
    else:
        read_b_outcome = "NOT_MET"
    reads.update(
        {
            "a": {
                "condition_met": read_a,
                "outcome": "B5_GRADEABLE" if read_a else "OFF_BAND_MILLISECONDS_ONLY",
            },
            "b": {"condition_met": read_b, "outcome": read_b_outcome},
            "c": {
                "condition_met": read_c,
                "outcome": (
                    "IDLE_GAP_CHANGES_LEVEL" if read_c else "IDLE_GAP_DOES_NOT_RELAX"
                ),
            },
            "d": {
                "condition_met": grade_met,
                "outcome": (
                    "80_PERCENT_GATE_MET" if grade_met else "MILLISECOND_SHORTFALL"
                ),
            },
        }
    )
    result.update(
        {
            "status": "EVALUATED",
            "arm_medians_ms": medians,
            "b3_minus_b2_ms": b3 - b2,
            "b3_over_b2_ratio": ratio,
            "b4_minus_b2_ms": b4 - b2,
            "grade_gate_met": grade_met,
            "candidate_minus_line_ms": b5 - GRADE_LINE_MS,
            "grade_shortfall_ms": max(0.0, b5 - GRADE_LINE_MS),
            "paired_gain_ms": paired_gain,
            "paired_gain_within_2ms": abs(paired_gain - EXPECTED_PAIRED_GAIN_MS) <= 2.0,
            "expected_paired_gain_ms": EXPECTED_PAIRED_GAIN_MS,
        }
    )
    return result


def write_analysis(
    status, error, runs, dry, evaluation, started, done, elapsed, stop_reason
):
    analysis = {
        "status": status,
        "error": error,
        "cause_line": "CAUSE=UNNAMED",
        "session_label": "R249",
        "session": {
            "start_iso": started,
            "done_iso": done,
            "elapsed_s": elapsed,
            "executed_arm_order": list(r236.EXECUTED_ARM_ORDER),
        },
        "actual_elapsed_s": elapsed,
        "hard_stop_s": r236.CAP_S,
        "lock_path": str(LOCK_PATH),
        "runs": runs,
        "read_evaluation": evaluation,
        "dry_run": dry,
        "percentage": "NOT_RUN",
        "anchor_percentage": "NOT_RUN",
        "decode": "FROZEN",
        "anchors": "UNCHANGED",
        "vllm": "UNTOUCHED",
        "pr": "UNCHANGED",
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    return analysis


def main():
    r236.BANKED = json.loads(BANKED_FILE.read_text())
    r236.preflight(r236.BANKED)
    if r236.md5_file(base.PROBES["A"]) != DRIVER_MD5:
        raise RuntimeError("WINDOW_A_DRIVER_MD5_MISMATCH")
    for runner in (ORIGINAL_RUNNER, IDLE_RUNNER):
        if not runner.exists():
            raise RuntimeError(f"missing_runner={runner}")
    parser_report = r236.parser_self_test()
    ROOT.mkdir(parents=True)
    r236.SESSION_LOG = ROOT / "session.log"
    dry = r236.dry_run(parser_report)
    dry.update(
        {
            "original_runner": str(ORIGINAL_RUNNER),
            "original_runner_md5": r236.md5_file(ORIGINAL_RUNNER),
            "idle_runner": str(IDLE_RUNNER),
            "idle_runner_md5": r236.md5_file(IDLE_RUNNER),
            "driver_md5": DRIVER_MD5,
            "control_wheel_md5": CONTROL_WHEEL,
            "candidate_wheel_md5": CANDIDATE_WHEEL,
            "unwrapped": True,
            "arm_specs": SPECS,
        }
    )
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    if dry["status"] != "PASS":
        write_analysis(
            dry["status"],
            dry.get("error"),
            [],
            dry,
            {"status": "NOT_EVALUATED"},
            None,
            None,
            0.0,
            None,
        )
        r236.log(
            f"R249-RESULT {json.dumps({'status': dry['status'], 'error': dry.get('error')}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R249_DRY_RUN_ONLY") == "1":
        write_analysis(
            "DRY_RUN_PASS",
            None,
            [],
            dry,
            {"status": "NOT_EVALUATED"},
            None,
            None,
            0.0,
            None,
        )
        r236.log("R249-DRY-RUN-PASS")
        return 0
    r236.START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    r236.START_MONO = time.monotonic()
    r236.EXECUTED_ARM_ORDER.clear()
    run_plan = {
        "start_iso": r236.START_ISO,
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "lock_path": str(LOCK_PATH),
        "expected_card_s": "20-35",
        "arm_specs": SPECS,
        "control_wheel_md5": CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "driver": str(base.PROBES["A"]),
        "driver_md5": DRIVER_MD5,
        "original_runner": str(ORIGINAL_RUNNER),
        "original_runner_md5": r236.md5_file(ORIGINAL_RUNNER),
        "idle_runner": str(IDLE_RUNNER),
        "idle_runner_md5": r236.md5_file(IDLE_RUNNER),
        "unwrapped": True,
        "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
        "prompt_tokens": 978,
        "bank_range_ms": [BANK_LOW_MS, BANK_HIGH_MS],
        "grade_line_ms": GRADE_LINE_MS,
        "expected_paired_gain_ms": EXPECTED_PAIRED_GAIN_MS,
        "memory_floor_bytes": r236.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "cause_line": "CAUSE=UNNAMED",
    }
    (ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    try:
        pre = r236.device_snapshot()
        r236.log(f"R249-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
        settled = poll_settled("pre-arm", pre.get("free_bytes"))
        r236.log(f"R249-PRE-ARM-SETTLED {json.dumps(settled, sort_keys=True)}")
    except Exception as exc:  # noqa: BLE001
        write_analysis(
            "GATE_FAIL",
            f"PRE_ARM:{exc}",
            [],
            dry,
            {"status": "NOT_EVALUATED"},
            r236.START_ISO,
            None,
            time.monotonic() - r236.START_MONO,
            None,
        )
        r236.log(
            f"R249-RESULT {json.dumps({'status': 'GATE_FAIL', 'error': f'PRE_ARM:{exc}'}, sort_keys=True)}"
        )
        return 1
    lock = LOCK_PATH.open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r249-graded-protocol\n")
        lock.flush()
        r236.log(
            f"R249-SESSION-START iso={r236.START_ISO} cap_s={r236.CAP_S} arms={len(SPECS)} lock={LOCK_PATH}"
        )
        runs = []
        stop_reason = None
        for order_index, arm_spec in enumerate(SPECS, 1):
            if r236.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            os.environ["R249_IDLE_S"] = str(arm_spec["idle_seconds"])
            os.environ["R249_ARM_ID"] = arm_spec["arm_id"]
            try:
                record = r236.invoke(arm_spec, order_index)
            except r236.ArmStartRefused as exc:
                stop_reason = str(exc)
                break
            except Exception as exc:  # noqa: BLE001
                stop_reason = f"{type(exc).__name__}: {exc}"
                break
            runs.append(record)
            if (
                record.get("failed_arm")
                or not record.get("complete_arm")
                or record.get("rc") != 0
                or record.get("death_list")
                or record.get("identity", {}).get("status") != "MATCH"
            ):
                stop_reason = f"FIRST_FAILED_ARM:{arm_spec['arm_id']}"
                break
            if answer_bad(record):
                stop_reason = f"ANSWER_CHECK_FAIL:{arm_spec['arm_id']}"
                break
        evaluation = evaluate(runs)
        status = (
            "COMPLETE"
            if not stop_reason
            and len(runs) == len(SPECS)
            and evaluation.get("status") == "EVALUATED"
            else "GATE_FAIL"
        )
        done_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - r236.START_MONO
        r236.log(
            f"R249-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_arm_order={json.dumps(r236.EXECUTED_ARM_ORDER)}"
        )
        write_analysis(
            status,
            stop_reason,
            runs,
            dry,
            evaluation,
            r236.START_ISO,
            done_iso,
            elapsed,
            stop_reason,
        )
        r236.log(
            f"R249-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'arms': [item.get('arm_id') for item in runs]}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
