#!/usr/bin/env python3
"""R250 two unwrapped fresh-process arms on window A."""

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
    "r250_r245_base", SCRIPT_DIR / "r245_driver.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
r236 = base.r236
r244 = base.r244
answer_spec = importlib.util.spec_from_file_location(
    "r250_answer_check", SCRIPT_DIR / "answer_check.py"
)
answer = importlib.util.module_from_spec(answer_spec)
answer_spec.loader.exec_module(answer)

ROOT = Path(os.environ.get("R250_RUN_ROOT", "/var/tmp/r250-runs"))
ORIGINAL_RUNNER = SCRIPT_DIR / "prompt_override_runner.py"
IDLE_RUNNER = SCRIPT_DIR / "r250_idle_runner.py"
BANKED_FILE = Path(
    os.environ.get("R250_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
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
EXPECTED_PAIRED_GAIN_MS = 10.99
LOCK_PATH = Path("/var/tmp/gpu.lock.1")

r236.ROOT = ROOT
r244.ROOT = ROOT
base.ROOT = ROOT
r236.BANKED_FILE = BANKED_FILE
r244.BANKED_FILE = BANKED_FILE
r236.WRAPPER = ORIGINAL_RUNNER
r244.WRAPPER = ORIGINAL_RUNNER
r236.CAP_S = 90.0
r236.ARM_BOUND_S = 90.0


def arm_specs():
    specs = [
        {
            "label": "C1-control-window-A-phi4-mini",
            "arm_id": "C1",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 1,
            "idle_seconds": 0,
            "runner": str(ORIGINAL_RUNNER),
        },
        {
            "label": "C2-candidate-window-A-phi4-mini",
            "arm_id": "C2",
            "arm": "candidate",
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
            "R250_IDLE_S": str(IDLE_BY_LABEL.get(label, 0)),
            "R250_ARM_ID": ARM_BY_LABEL.get(label, "UNKNOWN"),
            "R250_REGION": "A",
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
            f"R250-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r236.log(
        f"R250-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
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
    (ROOT / label / "r250-full.json").write_text(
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
        f"R250-ARM-SUMMARY {json.dumps({'arm_id': spec['arm_id'], 'rc': record.get('rc'), 'median_ms': record.get('median_ms'), 'spread_ms': record.get('spread_ms'), 'outlier_count': record.get('outlier_count'), 'runner_md5': runner_md5, 'algorithm_ids': algorithm_ids, 'phase_closure_median_ms': record.get('phase_closure_median_ms'), 'settled_error': settled_error}, sort_keys=True)}"
    )
    return record


r236.invoke = invoke


def answer_bad(item):
    return answer.answer_bad(item)


def evaluate(runs):
    by_id = {item.get("arm_id"): item for item in runs}
    reads = {
        label: {"condition_met": False, "outcome": "NOT_EVALUATED"} for label in "abcde"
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
    reads["d"] = {
        "condition_met": bool(answer_failures),
        "outcome": "ARM_WALL_NOT_RUN" if answer_failures else "NOT_MET",
    }
    reads["e"] = {
        "condition_met": bool(failed),
        "outcome": "MACHINE_TIME_SPENT" if failed else "NOT_MET",
    }
    if set(by_id) != {"C1", "C2"} or failed or answer_failures:
        if failed or answer_failures:
            result["status"] = "EVALUATED_WITH_ARM_FAILURE"
        return result
    medians = {arm: by_id[arm].get("median_ms") for arm in by_id}
    if not all(isinstance(value, (int, float)) for value in medians.values()):
        return result
    c1, c2 = medians["C1"], medians["C2"]
    in_band = BANK_LOW_MS <= c1 <= BANK_HIGH_MS
    paired_gain = c1 - c2
    grade_met = c2 <= GRADE_LINE_MS
    reads["a"] = {
        "condition_met": in_band,
        "outcome": "C2_GRADEABLE" if in_band else "OFF_BAND_MILLISECONDS_ONLY",
    }
    reads["b"] = {
        "condition_met": not in_band,
        "outcome": "SAME_SESSION_YARDSTICK_REQUIRED" if not in_band else "NOT_MET",
    }
    reads["c"] = {
        "condition_met": abs(paired_gain - EXPECTED_PAIRED_GAIN_MS) <= 2.0,
        "outcome": (
            "PAIRED_GAIN_WITHIN_2MS"
            if abs(paired_gain - EXPECTED_PAIRED_GAIN_MS) <= 2.0
            else "PAIRED_GAIN_DIFFERS"
        ),
    }
    result.update(
        {
            "status": "EVALUATED",
            "arm_medians_ms": medians,
            "control_in_bank_state": in_band,
            "candidate_grade_gate_met": grade_met,
            "candidate_minus_line_ms": c2 - GRADE_LINE_MS,
            "candidate_shortfall_ms": max(0.0, c2 - GRADE_LINE_MS),
            "paired_gain_ms": paired_gain,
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
        "session_label": "R250",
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


def _base_main():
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
            f"R250-RESULT {json.dumps({'status': dry['status'], 'error': dry.get('error')}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R250_DRY_RUN_ONLY") == "1":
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
        r236.log("R250-DRY-RUN-PASS")
        return 0
    r236.START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    r236.START_MONO = time.monotonic()
    r236.EXECUTED_ARM_ORDER.clear()
    run_plan = {
        "start_iso": r236.START_ISO,
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "lock_path": str(LOCK_PATH),
        "expected_card_s": "10-15",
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
        r236.log(f"R250-PRE-ARM-OCCUPANTS {json.dumps(pre, sort_keys=True)}")
        settled = poll_settled("pre-arm", pre.get("free_bytes"))
        r236.log(f"R250-PRE-ARM-SETTLED {json.dumps(settled, sort_keys=True)}")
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
            f"R250-RESULT {json.dumps({'status': 'GATE_FAIL', 'error': f'PRE_ARM:{exc}'}, sort_keys=True)}"
        )
        return 1
    lock = LOCK_PATH.open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r250-graded-protocol\n")
        lock.flush()
        r236.log(
            f"R250-SESSION-START iso={r236.START_ISO} cap_s={r236.CAP_S} arms={len(SPECS)} lock={LOCK_PATH}"
        )
        runs = []
        stop_reason = None
        for order_index, arm_spec in enumerate(SPECS, 1):
            if r236.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            os.environ["R250_IDLE_S"] = str(arm_spec["idle_seconds"])
            os.environ["R250_ARM_ID"] = arm_spec["arm_id"]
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
            f"R250-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_arm_order={json.dumps(r236.EXECUTED_ARM_ORDER)}"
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
            f"R250-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'arms': [item.get('arm_id') for item in runs]}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def opening_report():
    import subprocess

    lines = [f"R250-OPENING lock_path={LOCK_PATH}"]
    try:
        with LOCK_PATH.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.write("r250-two-arm-grade\n")
            handle.flush()
        lines.append(f"R250-LOCK-APPEND status=SUCCEEDED lock_path={LOCK_PATH}")
    except Exception as exc:
        lines.append(
            f"R250-LOCK-APPEND status=FAILED lock_path={LOCK_PATH} error={type(exc).__name__}: {exc}"
        )
        print("\n".join(lines), flush=True)
        raise
    commands = [
        ("DF_HOME", ["df", "-h", str(r236.AHOME)]),
        ("QUOTA_REPORT", ["sh", "-c", "quota 2>&1; getquota 2>&1"]),
        ("HOME_SIZE", ["du", "-sh", str(r236.AHOME)]),
        (
            "HOME_FIVE_LARGEST",
            ["sh", "-c", f"du -sh {r236.AHOME}/* 2>/dev/null | sort -h | tail -5"],
        ),
    ]
    for label, command in commands:
        try:
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=25, check=False
            )
            output = (proc.stdout + proc.stderr).strip()
            lines.append(f"R250-{label} rc={proc.returncode}\n{output}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"R250-{label} error={type(exc).__name__}: {exc}")
    print("\n".join(lines), flush=True)
    Path(os.environ.get("R250_OPENING_LOG", "/var/tmp/r250-opening.log")).write_text(
        "\n".join(lines) + "\n"
    )


def main():
    try:
        opening_report()
        return _base_main()
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        ROOT.mkdir(parents=True, exist_ok=True)
        r236.SESSION_LOG = ROOT / "session.log"
        r236.log(f"R250-FIRST-COMMAND-ERROR {error}")
        (ROOT / "first-command-error.txt").write_text(error + "\n")
        if not (ROOT / "analysis.json").exists():
            write_analysis(
                "GATE_FAIL",
                error,
                [],
                {"status": "NOT_RUN"},
                {"status": "NOT_EVALUATED"},
                None,
                None,
                0.0,
                None,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
