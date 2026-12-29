#!/usr/bin/env python3
"""R248 five fresh-process repetition-protocol arms on window A."""

import fcntl
import importlib.util
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r248_r245_base", SCRIPT_DIR / "r245_driver.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
r236 = base.r236
r244 = base.r244

ROOT = Path(os.environ.get("R248_RUN_ROOT", "/var/tmp/r248-runs"))
RUNNER = Path(os.environ.get("R248_RUNNER", str(SCRIPT_DIR / "r248_runner.py")))
BANKED_FILE = Path(
    os.environ.get("R248_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
DRIVER_MD5 = "827fc065c4d507d7549af16a45b98846"
CONTROL_WHEEL = "637ff91e27b1ed966bec41335bd6e674"
CANDIDATE_WHEEL = "2c9dfd4e5611b5defd39e3d745d4c95d"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
BANK_LOW_MS = 131.9404
BANK_HIGH_MS = 138.8661
CANDIDATE_LINE_MS = 127.2232
EXPECTED_PAIRED_GAIN_MS = -13.0
READ_B_TOLERANCE_MS = 2.0

r236.ROOT = ROOT
r244.ROOT = ROOT
base.ROOT = ROOT
r236.BANKED_FILE = BANKED_FILE
r244.BANKED_FILE = BANKED_FILE
r236.WRAPPER = RUNNER
r244.WRAPPER = RUNNER
r236.CAP_S = 120.0
r236.ARM_BOUND_S = 120.0


def arm_specs():
    specs = [
        {
            "label": "A1-control-window-A-phi4-mini",
            "arm_id": "A1",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 4,
            "steady_required": 3,
            "discarded": False,
            "window": "A",
            "round": 1,
            "idle_seconds": 0,
        },
        {
            "label": "A2-control-window-A-phi4-mini",
            "arm_id": "A2",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 2,
            "idle_seconds": 0,
        },
        {
            "label": "A3-control-window-A-phi4-mini",
            "arm_id": "A3",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 22,
            "steady_required": 21,
            "discarded": False,
            "window": "A",
            "round": 3,
            "idle_seconds": 0,
        },
        {
            "label": "A4-control-window-A-phi4-mini",
            "arm_id": "A4",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 4,
            "idle_seconds": 60,
        },
        {
            "label": "A5-candidate-window-A-phi4-mini",
            "arm_id": "A5",
            "arm": "candidate",
            "face": "phi4-mini",
            "phase": "protocol",
            "reps": 10,
            "steady_required": 9,
            "discarded": False,
            "window": "A",
            "round": 5,
            "idle_seconds": 0,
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
            "R248_IDLE_S": str(IDLE_BY_LABEL.get(label, 0)),
            "R248_ARM_ID": ARM_BY_LABEL.get(label, "UNKNOWN"),
            "R248_REGION": "A",
        }
    )
    return env


r236.base_env = base_env


def poll_settled(phase, pre_stop_free):
    previous = None
    equal_samples = 0
    snapshot = None
    for sample in range(1, 51):
        snapshot = r236.device_snapshot()
        free = snapshot.get("free_bytes")
        r236.log(
            f"R248-VRAM-SAMPLE phase={phase} sample={sample} pre_stop_free={pre_stop_free} free_bytes={free} target_occupants={json.dumps(snapshot.get('target_occupants', []), sort_keys=True)}"
        )
        equal_samples = equal_samples + 1 if previous == free else 0
        previous = free
        if sample >= 10 and equal_samples >= 5:
            break
        if sample < 50:
            time.sleep(0.2)
    settled = sample >= 10 and equal_samples >= 5
    r236.log(
        f"R248-VRAM-SETTLED phase={phase} samples={sample} pre_stop_free={pre_stop_free} free_bytes={snapshot.get('free_bytes') if snapshot else None} settled={int(settled)}"
    )
    if not settled:
        raise RuntimeError(f"VRAM_NOT_SETTLED:{phase}")
    return snapshot


def digest_gate_from_log(text):
    lines = text.splitlines()
    expected = sum(line.startswith("R70-REP ") for line in lines)
    rep_lines = {}
    count_line = None
    for lineno, line in enumerate(lines, 1):
        if line.startswith("R248-REP "):
            try:
                payload = json.loads(line.split(" ", 1)[1])
                rep_lines[payload.get("rep")] = lineno
            except (json.JSONDecodeError, IndexError):
                pass
        if line.startswith("R248-DIGEST-COUNT "):
            count_line = lineno
    entries = []
    for line in lines:
        if not line.startswith("R248-CAPTURED-DIGEST "):
            continue
        try:
            entry = json.loads(line.split(" ", 1)[1])
        except (json.JSONDecodeError, IndexError):
            continue
        entry["log_line"] = rep_lines.get(entry.get("index"), count_line)
        entries.append(entry)
    if entries:
        captured = len(entries)
    else:
        match = re.search(r"R248-DIGEST-COUNT expected=\d+ captured=(\d+)", text)
        captured = int(match.group(1)) if match else 0
    return {
        "expected_from_observed_log": expected,
        "captured_count": captured,
        "pass": expected == captured,
        "captured_digests": entries,
    }


def planted_bad_case():
    lines = ["R70-REP {}"] * 4
    lines += [
        "R248-CAPTURED-DIGEST "
        + json.dumps(
            {"index": index, "logits_sha256": f"planted-{index}", "source": "planted"},
            sort_keys=True,
        )
        for index in range(3)
    ]
    return digest_gate_from_log("\n".join(lines))


original_r245_invoke = r236.invoke
REQUIRED_REP_FIELDS = (
    "rep",
    "cold",
    "error",
    "region",
    "window",
    "wall_ms",
    "cache_peak",
    "effective_cap",
    "hits",
    "inserts",
    "evictions",
    "resident_entries",
    "non_cache_active_bytes",
    "logits_sha256",
    "stream_sha",
)


def invoke(spec, order_index):
    record = original_r245_invoke(spec, order_index)
    label = spec["label"]
    full_path = ROOT / label / "r248-full.json"
    full = json.loads(full_path.read_text()) if full_path.exists() else {}
    log_path = ROOT / f"{label}.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    digest_gate = digest_gate_from_log(text)
    algorithm_ids = sorted(
        set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text))
    )
    per_rep = [
        {key: item.get(key) for key in REQUIRED_REP_FIELDS}
        for item in full.get("reps", [])
    ]
    record.update(
        {
            "arm_id": spec["arm_id"],
            "region": "A",
            "window": "A",
            "driver": str(base.PROBES["A"]),
            "driver_md5": DRIVER_MD5,
            "idle_seconds": spec["idle_seconds"],
            "algorithm_ids": algorithm_ids,
            "per_rep": per_rep,
            "digest_gate": digest_gate,
            "digest_gate_fail": not digest_gate["pass"],
        }
    )
    full.update(
        {
            "arm_id": spec["arm_id"],
            "region": "A",
            "window": "A",
            "driver_md5": DRIVER_MD5,
            "idle_seconds": spec["idle_seconds"],
            "algorithm_ids": algorithm_ids,
            "digest_gate": digest_gate,
        }
    )
    if full_path.exists():
        full_path.write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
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
        f"R248-DIGEST-GATE label={label} {json.dumps(digest_gate, sort_keys=True)}"
    )
    r236.log(f"R248-ALGORITHM-IDS label={label} ids={json.dumps(algorithm_ids)}")
    r236.log(
        f"R248-ARM-SUMMARY {json.dumps({'arm_id': spec['arm_id'], 'rc': record.get('rc'), 'median_ms': record.get('median_ms'), 'spread_ms': record.get('spread_ms'), 'outlier_count': record.get('outlier_count'), 'algorithm_ids': algorithm_ids, 'settled_error': settled_error}, sort_keys=True)}"
    )
    return record


r236.invoke = invoke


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
        "logits_move_arms": [],
    }
    failed = [
        arm
        for arm, item in by_id.items()
        if item.get("failed_arm")
        or not item.get("complete_arm")
        or item.get("rc") != 0
        or item.get("death_list")
    ]
    logits_bad = []
    for arm, item in by_id.items():
        reps = item.get("per_rep", [])
        if not reps or any(
            item.get("logits_sha256") != EXPECTED_LOGITS for item in reps
        ):
            logits_bad.append(arm)
    result["failed_arms"] = failed
    result["logits_move_arms"] = logits_bad
    reads["e"] = {
        "condition_met": bool(logits_bad),
        "outcome": "ARM_WALL_NOT_RUN" if logits_bad else "NOT_MET",
    }
    reads["f"] = {
        "condition_met": bool(failed),
        "outcome": "MACHINE_TIME_SPENT" if failed else "NOT_MET",
    }
    if set(by_id) != {"A1", "A2", "A3", "A4", "A5"}:
        if failed or logits_bad:
            result["status"] = "EVALUATED_WITH_ARM_FAILURE"
        return result
    if failed or logits_bad:
        result["status"] = "EVALUATED_WITH_ARM_FAILURE"
        return result
    medians = {arm: by_id[arm].get("median_ms") for arm in by_id}
    if not all(isinstance(value, (int, float)) for value in medians.values()):
        return result
    a1, a2, a3, a4, a5 = (medians[arm] for arm in ("A1", "A2", "A3", "A4", "A5"))
    read_a = BANK_LOW_MS <= a2 <= BANK_HIGH_MS and a3 >= a2 * 1.05
    read_b = (
        all(value > BANK_HIGH_MS for value in (a1, a2, a3))
        and max(a1, a2, a3) - min(a1, a2, a3) <= READ_B_TOLERANCE_MS
    )
    read_c = abs(a4 - a2) / a2 > 0.03
    paired_gain = a5 - a2
    read_d = abs(paired_gain - EXPECTED_PAIRED_GAIN_MS) <= 2.0
    reads.update(
        {
            "a": {
                "condition_met": read_a,
                "outcome": "GRADED_WINDOW_A_WALL" if read_a else "NOT_MET",
            },
            "b": {
                "condition_met": read_b,
                "outcome": (
                    "PROTOCOL_DOES_NOT_EXPLAIN_SESSION_STATE" if read_b else "NOT_MET"
                ),
            },
            "c": {
                "condition_met": read_c,
                "outcome": "SESSION_LEVEL_EFFECT" if read_c else "NOT_MET",
            },
            "d": {
                "condition_met": read_d,
                "outcome": (
                    "GAIN_PROTOCOL_INDEPENDENT" if read_d else "GAIN_REMEASURE_REQUIRED"
                ),
            },
        }
    )
    result.update(
        {
            "status": "EVALUATED",
            "arm_medians_ms": medians,
            "graded_window_A_wall_ms": a5 if read_a else "NOT_RUN",
            "candidate_line_ms": CANDIDATE_LINE_MS,
            "candidate_minus_line_ms": a5 - CANDIDATE_LINE_MS if read_a else "NOT_RUN",
            "paired_gain_ms": paired_gain,
            "expected_paired_gain_ms": EXPECTED_PAIRED_GAIN_MS,
            "read_b_tolerance_ms": READ_B_TOLERANCE_MS,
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
        "session_label": "R248",
        "session": {
            "start_iso": started,
            "done_iso": done,
            "elapsed_s": elapsed,
            "executed_arm_order": list(r236.EXECUTED_ARM_ORDER),
        },
        "actual_elapsed_s": elapsed,
        "hard_stop_s": r236.CAP_S,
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
    parser_report = r236.parser_self_test()
    ROOT.mkdir(parents=True)
    r236.SESSION_LOG = ROOT / "session.log"
    dry = r236.dry_run(parser_report)
    dry.update(
        {
            "runner": str(RUNNER),
            "runner_md5": r236.md5_file(RUNNER),
            "driver_md5": DRIVER_MD5,
            "control_wheel_md5": CONTROL_WHEEL,
            "candidate_wheel_md5": CANDIDATE_WHEEL,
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
            f"R248-RESULT {json.dumps({'status': dry['status'], 'error': dry.get('error')}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R248_PLANTED_BAD_CASE") == "1":
        planted = planted_bad_case()
        resolved = [
            {"arm_id": item["spec"]["arm_id"], "command": item["resolved"]["command"]}
            for item in dry.get("arms", [])
        ]
        (ROOT / "planted-bad-case.json").write_text(
            json.dumps(
                {"gate": planted, "resolved_commands": resolved},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        for item in resolved:
            r236.log(
                f"R248-RESOLVED-COMMAND arm={item['arm_id']} command={json.dumps(item['command'])}"
            )
        r236.log(f"R248-PLANTED-BAD-CASE {json.dumps(planted, sort_keys=True)}")
        return 0
    if os.environ.get("R248_DRY_RUN_ONLY") == "1":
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
        r236.log("R248-DRY-RUN-PASS")
        return 0
    r236.START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    r236.START_MONO = time.monotonic()
    r236.EXECUTED_ARM_ORDER.clear()
    run_plan = {
        "start_iso": r236.START_ISO,
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "expected_card_s": "30-45 plus the 60 s idle arm",
        "arm_specs": SPECS,
        "control_wheel_md5": CONTROL_WHEEL,
        "candidate_wheel_md5": CANDIDATE_WHEEL,
        "driver": str(base.PROBES["A"]),
        "driver_md5": DRIVER_MD5,
        "runner": str(RUNNER),
        "runner_md5": r236.md5_file(RUNNER),
        "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
        "prompt_tokens": 978,
        "bank_range_ms": [BANK_LOW_MS, BANK_HIGH_MS],
        "candidate_line_ms": CANDIDATE_LINE_MS,
        "expected_paired_gain_ms": EXPECTED_PAIRED_GAIN_MS,
        "read_b_tolerance_ms": READ_B_TOLERANCE_MS,
        "memory_floor_bytes": r236.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "cause_line": "CAUSE=UNNAMED",
    }
    (ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    lock = (r236.AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r248-repetition-protocol\n")
        lock.flush()
        r236.log(
            f"R248-SESSION-START iso={r236.START_ISO} cap_s={r236.CAP_S} arms={len(SPECS)}"
        )
        runs = []
        stop_reason = None
        for order_index, arm_spec in enumerate(SPECS, 1):
            if r236.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            os.environ["R248_IDLE_S"] = str(arm_spec["idle_seconds"])
            os.environ["R248_ARM_ID"] = arm_spec["arm_id"]
            try:
                record = r236.invoke(arm_spec, order_index)
            except r236.ArmStartRefused as exc:
                stop_reason = str(exc)
                break
            except Exception as exc:  # noqa: BLE001
                stop_reason = f"{type(exc).__name__}: {exc}"
                break
            runs.append(record)
            identity_status = record.get("identity", {}).get("status")
            if (
                record.get("failed_arm")
                or not record.get("complete_arm")
                or record.get("rc") != 0
                or record.get("death_list")
                or identity_status in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")
            ):
                stop_reason = f"FIRST_FAILED_ARM:{arm_spec['arm_id']}"
                break
            if record.get("digest_gate_fail"):
                stop_reason = f"DIGEST_GATE_FAIL:{arm_spec['arm_id']}"
                break
            if any(
                item.get("logits_sha256") != EXPECTED_LOGITS
                for item in record.get("per_rep", [])
            ):
                stop_reason = f"LOGITS_MOVE:{arm_spec['arm_id']}"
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
            f"R248-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_arm_order={json.dumps(r236.EXECUTED_ARM_ORDER)}"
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
            f"R248-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'arms': [item.get('arm_id') for item in runs]}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
