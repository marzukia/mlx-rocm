#!/usr/bin/env python3
"""R245 gated-face, window-A, three-round rotated board."""

import fcntl
import importlib.util
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault(
    "R244_RUN_ROOT", os.environ.get("R245_RUN_ROOT", "/var/tmp/r245-runs")
)
os.environ.setdefault("R244_CAP_S", "120")
os.environ.setdefault("R244_ARM_BOUND_S", "120")
base_spec = importlib.util.spec_from_file_location(
    "r245_r244_base", SCRIPT_DIR / "r244_driver.py"
)
r244 = importlib.util.module_from_spec(base_spec)
base_spec.loader.exec_module(r244)
r236 = r244.r236
ROOT = Path(os.environ.get("R245_RUN_ROOT", "/var/tmp/r245-runs"))
r244.ROOT = ROOT
r236.ROOT = ROOT
r236.CAP_S = 120.0
r236.ARM_BOUND_S = 120.0
r236.REPS = 22
r236.STEADY_REQUIRED = 21
AHOME = r244.AHOME
PROBES = r244.PROBES
PROBE_MD5 = r244.PROBE_MD5
WRAPPER = r244.WRAPPER
BANKED_FILE = r244.BANKED_FILE
FACE = "phi4-mini"
LOW_MS = 131.9404
HIGH_MS = 138.8661
BANKED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def arm_specs():
    specs = []
    for round_no in (1, 2, 3):
        specs.append(
            {
                "label": f"round-{round_no}-warmup-control-window-A-{FACE}",
                "arm": "control",
                "face": FACE,
                "phase": "warm-up",
                "reps": 4,
                "steady_required": 3,
                "discarded": True,
                "window": "A",
                "round": round_no,
            }
        )
        order = ("candidate", "control") if round_no == 2 else ("control", "candidate")
        for arm in order:
            specs.append(
                {
                    "label": f"round-{round_no}-{arm}-window-A-{FACE}",
                    "arm": arm,
                    "face": FACE,
                    "phase": "paired",
                    "reps": 22,
                    "steady_required": 21,
                    "window": "A",
                    "round": round_no,
                }
            )
        specs.append(
            {
                "label": f"round-{round_no}-closing-control-window-A-{FACE}",
                "arm": "control",
                "face": FACE,
                "phase": "final-control",
                "reps": 22,
                "steady_required": 21,
                "window": "A",
                "round": round_no,
            }
        )
    if len(specs) != 12:
        raise RuntimeError("R245_ARM_SPEC_COUNT")
    r244.LABEL_WINDOW.clear()
    r244.LABEL_WINDOW.update({item["label"]: item["window"] for item in specs})
    return specs


r244.arm_specs = arm_specs
r236.arm_specs = arm_specs
base_invoke = r244.original_invoke


def invoke(spec, order_index):
    record = base_invoke(spec, order_index)
    window = spec["window"]
    walls = [
        item.get("wall_ms")
        for item in record.get("memory", {}).get("per_rep", [])
        if not item.get("cold")
        and not item.get("error")
        and isinstance(item.get("wall_ms"), (int, float))
    ]
    median = record.get("median_ms")
    outliers = [
        wall for wall in walls if isinstance(median, (int, float)) and wall > 2 * median
    ]
    record.update(
        {
            "window": window,
            "region": window,
            "round": spec["round"],
            "driver": str(PROBES[window]),
            "driver_md5": r236.md5_file(PROBES[window]),
            "walls_ms": walls,
            "outlier_count": len(outliers),
            "outlier_walls_ms": outliers,
        }
    )
    record["result_sha256"] = r236.result_digest(record)
    produced = ROOT / spec["label"] / f"{spec['face']}-unprofiled.json"
    produced.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    Path(record["result_path"]).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    r236.log(
        f"R245-ARM-REGION label={spec['label']} round={spec['round']} region={window} driver={PROBES[window]} driver_md5={record['driver_md5']} walls_ms={json.dumps(walls)} outlier_count={len(outliers)}"
    )
    return record


r236.invoke = invoke


def sem_ms(record):
    walls = record.get("walls_ms", [])
    return statistics.stdev(walls) / (len(walls) ** 0.5) if len(walls) > 1 else None


def round_summary(round_no, runs):
    pair = [
        item
        for item in runs
        if item.get("round") == round_no and item.get("phase") == "paired"
    ]
    closing = next(
        (
            item
            for item in runs
            if item.get("round") == round_no and item.get("phase") == "final-control"
        ),
        None,
    )
    if len(pair) != 2:
        return {"round": round_no, "status": "UNVERIFIED", "graded": False}
    control = next(item for item in pair if item["arm"] == "control")
    candidate = next(item for item in pair if item["arm"] == "candidate")
    measured = all(isinstance(item.get("median_ms"), (int, float)) for item in pair)
    control_median = control.get("median_ms") if measured else None
    candidate_median = candidate.get("median_ms") if measured else None
    closing_median = closing.get("median_ms") if closing else None
    closing_agreement = (
        isinstance(control_median, (int, float))
        and isinstance(closing_median, (int, float))
        and control_median != 0
        and abs(closing_median - control_median) / control_median <= 0.02
    )
    complete = all(
        item.get("complete_arm") and item.get("rc") == 0 and not item.get("death_list")
        for item in pair
    ) and (
        closing is not None
        and closing.get("complete_arm")
        and closing.get("rc") == 0
        and not closing.get("death_list")
    )
    in_band = (
        isinstance(control_median, (int, float)) and LOW_MS <= control_median <= HIGH_MS
    )
    output_move = candidate.get("identity", {}).get("status") == "OUTPUT_MOVE"
    graded = bool(complete and in_band and closing_agreement)
    return {
        "round": round_no,
        "status": (
            "GRADED"
            if graded
            else (
                "CONTROL_SLOW"
                if isinstance(control_median, (int, float)) and control_median > HIGH_MS
                else "UNVERIFIED"
            )
        ),
        "graded": graded,
        "executed_order": [item["arm"] for item in pair],
        "control_rc": control.get("rc"),
        "candidate_rc": candidate.get("rc"),
        "closing_rc": closing.get("rc") if closing else None,
        "control_median_ms": control_median,
        "candidate_median_ms": candidate_median,
        "candidate_minus_control_delta_ms": (
            candidate_median - control_median if measured else None
        ),
        "control_sem_ms": sem_ms(control),
        "candidate_sem_ms": sem_ms(candidate),
        "control_spread_ms": control.get("spread_ms"),
        "candidate_spread_ms": candidate.get("spread_ms"),
        "control_outlier_count": control.get("outlier_count"),
        "candidate_outlier_count": candidate.get("outlier_count"),
        "closing_control_median_ms": closing_median,
        "closing_control_outlier_count": (
            closing.get("outlier_count") if closing else None
        ),
        "closing_agreement_within_2_percent": closing_agreement,
        "control_in_band": in_band,
        "control_identity": control.get("identity", {}).get("status"),
        "candidate_identity": candidate.get("identity", {}).get("status"),
        "closing_identity": (
            closing.get("identity", {}).get("status") if closing else None
        ),
        "control_logits_sha256": control.get("logits_sha256"),
        "candidate_logits_sha256": candidate.get("logits_sha256"),
        "closing_logits_sha256": closing.get("logits_sha256") if closing else None,
        "control_stream_sha": control.get("stream_sha"),
        "candidate_stream_sha": candidate.get("stream_sha"),
        "closing_stream_sha": closing.get("stream_sha") if closing else None,
        "wall_quote_status": (
            "NO_WALL_QUOTE_OUTPUT_MOVE"
            if output_move
            else ("MEASURED" if measured else "NOT_RUN")
        ),
        "output_move": output_move,
        "death_list": control.get("death_list", [])
        + candidate.get("death_list", [])
        + (closing.get("death_list", []) if closing else []),
    }


def evaluate(runs):
    round_numbers = sorted({item["round"] for item in runs if "round" in item})
    summaries = [round_summary(number, runs) for number in round_numbers]
    graded_round = next((item["round"] for item in summaries if item["graded"]), None)
    all_slow = len(summaries) == 3 and all(
        isinstance(item.get("control_median_ms"), (int, float))
        and item["control_median_ms"] > HIGH_MS
        for item in summaries
    )
    overlap = True
    for index, left in enumerate(summaries):
        for right in summaries[index + 1 :]:
            if not all(
                isinstance(item.get(key), (int, float))
                for item in (left, right)
                for key in ("control_median_ms", "control_sem_ms")
            ):
                overlap = False
                continue
            if (
                abs(left["control_median_ms"] - right["control_median_ms"])
                > left["control_sem_ms"] + right["control_sem_ms"]
            ):
                overlap = False
    output_move = any(item.get("output_move") for item in summaries)
    failures = any(item.get("death_list") for item in summaries)
    return {
        "rounds": summaries,
        "rounds_executed": round_numbers,
        "graded_round": graded_round,
        "all_control_slow": all_slow,
        "round_shifts_overlap": overlap,
        "reads": {
            "a": {
                "condition_met": graded_round is not None,
                "graded_round": graded_round,
            },
            "b": {
                "condition_met": bool(all_slow and overlap and len(summaries) == 3),
                "all_control_slow": all_slow,
                "round_shifts_overlap": overlap,
            },
            "c": {
                "condition_met": bool(len(summaries) == 3 and not overlap),
                "rounds_disagree": len(summaries) == 3 and not overlap,
            },
            "d": {"condition_met": output_move, "output_move": output_move},
            "e": {"condition_met": failures, "death_or_failure": failures},
        },
    }


def write_analysis(
    status,
    error,
    runs,
    dry,
    parser_report,
    specs,
    started,
    done_iso,
    elapsed,
    completion_reason=None,
):
    evaluation = evaluate(runs)
    failed_arms = [
        item["label"]
        for item in runs
        if item.get("failed_arm") or not item.get("complete_arm")
    ]
    refused_arms = []
    identity_gate_fail_arms = [
        item["label"]
        for item in runs
        if item.get("identity", {}).get("status")
        in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")
    ]
    death_faces = sorted({item["face"] for item in runs if item.get("death_list")})
    board_complete = status == "COMPLETE"
    analysis = {
        "status": status,
        "error": error,
        "completion_reason": completion_reason,
        "session_started": started is not None,
        "session": {
            "start_iso": started,
            "done_iso": done_iso,
            "elapsed_s": elapsed,
            "executed_arm_order": r236.EXECUTED_ARM_ORDER,
        },
        "runs": runs,
        "round_evaluation": evaluation,
        "failed_arms": failed_arms,
        "refused_arms": refused_arms,
        "identity_gate_fail_arms": identity_gate_fail_arms,
        "death_faces": death_faces,
        "dry_run": dry,
        "parser_self_test": parser_report,
        "expected_arms": len(specs),
        "actual_arms": len(runs),
        "rounds_planned": 3,
        "board_complete": board_complete,
        "session_label": "CLOUDY_ASSIGNS",
        "percentage": "NOT_RUN",
        "anchor_percentage": "NOT_RUN",
        "decode": "FROZEN",
        "anchors": "UNCHANGED",
        "vllm": "UNTOUCHED",
        "pr": "UNCHANGED",
        "cause_line": "CAUSE=UNNAMED",
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "memory_floor_bytes": r236.MEMORY_FLOOR_BYTES,
        "session_abort": "FIRST_FAILED_ARM_OR_GRADED_ROUND_OR_HARD_STOP",
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    return analysis


def main():
    r236.BANKED = json.loads(BANKED_FILE.read_text())
    r236.preflight(r236.BANKED)
    for window, path in PROBES.items():
        if r236.md5_file(path) != PROBE_MD5[window]:
            raise RuntimeError(f"PROBE_MD5_MISMATCH window={window}")
    if r236.md5_file(WRAPPER) != "a000331642195c939c6a850417ff4fb9":
        raise RuntimeError("WRAPPER_MD5_MISMATCH")
    parser_report = r236.parser_self_test()
    specs = arm_specs()
    ROOT.mkdir(parents=True)
    r236.SESSION_LOG = ROOT / "session.log"
    r236.START_ISO = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    r236.START_MONO = time.monotonic()
    r236.EXECUTED_ARM_ORDER.clear()
    run_plan = {
        "start_iso": r236.START_ISO,
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "session_abort": "FIRST_FAILED_ARM_OR_GRADED_ROUND_OR_HARD_STOP",
        "memory_floor_bytes": r236.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "face": FACE,
        "window": "A",
        "rounds_planned": 3,
        "arms_per_round": 4,
        "expected_arms": len(specs),
        "arm_specs": specs,
        "rotation": "ROUND_1_CONTROL_FIRST; ROUND_2_CANDIDATE_FIRST; ROUND_3_CONTROL_FIRST",
        "warmup": "DISCARDED_4_REPS_3_STEADY_PER_ROUND",
        "paired_arms": "22_REPS_21_STEADY_PER_ARM",
        "closing_control": "WINDOW_A_PHI4_MINI_22_REPS_21_STEADY_PER_ROUND",
        "control_wheel": r236.CONTROL_WHEEL,
        "control_head": r236.CONTROL_HEAD,
        "candidate_wheel": r236.CANDIDATE_WHEEL,
        "candidate_build_head": r236.CANDIDATE_BUILD_HEAD,
        "candidate_probe_head": r236.CANDIDATE_PROBE_HEAD,
        "probe_md5": {"A": PROBE_MD5["A"]},
        "wrapper_md5": r236.md5_file(WRAPPER),
        "control_band_ms": [LOW_MS, HIGH_MS],
        "decode": "FROZEN",
        "percentage": "NOT_RUN",
        "cause_line": "CAUSE=UNNAMED",
    }
    (ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    r236.log(f"R245-PARSER-SELFTEST {json.dumps(parser_report, sort_keys=True)}")
    dry = r236.dry_run(parser_report)
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    if dry["status"] != "PASS":
        write_analysis(
            dry["status"], dry["error"], [], dry, parser_report, specs, None, None, 0.0
        )
        r236.log(
            f"R245-RESULT {json.dumps({'status': dry['status'], 'error': dry['error'], 'session_started': False}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R245_DRY_RUN_ONLY") == "1":
        write_analysis(
            "DRY_RUN_PASS", None, [], dry, parser_report, specs, None, None, 0.0
        )
        r236.log(f"R245-DRY-RUN-PASS arms={len(specs)}")
        return 0
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r245-graded-window\n")
        lock.flush()
        r236.log(
            f"R245-SESSION-START iso={r236.START_ISO} cap_s={r236.CAP_S} arm_bound_s={r236.ARM_BOUND_S} arms={len(specs)}"
        )
        runs = []
        failed_arms = []
        refused_arms = []
        identity_gate_fail_arms = []
        death_faces = set()
        stop_reason = None
        completion_reason = None
        for order_index, spec in enumerate(specs, 1):
            if r236.remaining() <= 0:
                stop_reason = "CARD_HARD_STOP"
                break
            try:
                record = r236.invoke(spec, order_index)
            except r236.ArmStartRefused as exc:
                refused_arms.append(
                    {"label": exc.label, "device": exc.snapshot, "error": str(exc)}
                )
                stop_reason = str(exc)
                break
            runs.append(record)
            if record.get("death_list"):
                death_faces.add(record["face"])
            if record.get("identity", {}).get("status") in (
                "IDENTITY_UNEVALUABLE",
                "IDENTITY_GATE_FAIL",
            ):
                identity_gate_fail_arms.append(record["label"])
            if record.get("failed_arm") or not record.get("complete_arm"):
                failed_arms.append(record["label"])
                stop_reason = f"FIRST_FAILED_ARM:{record['label']}"
                break
            if spec["phase"] == "final-control":
                summary = round_summary(spec["round"], runs)
                r236.log(f"R245-ROUND-SUMMARY {json.dumps(summary, sort_keys=True)}")
                if summary["graded"]:
                    completion_reason = f"GRADED_ROUND:{spec['round']}"
                    stop_reason = completion_reason
                    break
        evaluation = evaluate(runs)
        executed_rounds = evaluation["rounds_executed"]
        if completion_reason is None and not stop_reason and len(executed_rounds) == 3:
            if evaluation["all_control_slow"] and evaluation["round_shifts_overlap"]:
                completion_reason = "ALL_CONTROL_SLOW_SHIFTS_AGREE"
            elif len(executed_rounds) == 3 and not evaluation["round_shifts_overlap"]:
                completion_reason = "ROUNDS_DISAGREE"
            else:
                completion_reason = "ALL_ROUNDS_EXECUTED"
        done_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - r236.START_MONO
        board_complete = (
            completion_reason is not None
            and not failed_arms
            and not refused_arms
            and not identity_gate_fail_arms
            and not death_faces
        )
        status = "COMPLETE" if board_complete else "GATE_FAIL"
        error = None if board_complete else stop_reason
        analysis = write_analysis(
            status,
            error,
            runs,
            dry,
            parser_report,
            specs,
            r236.START_ISO,
            done_iso,
            elapsed,
            completion_reason,
        )
        analysis["refused_arms"] = refused_arms
        analysis["failed_arms"] = failed_arms
        analysis["identity_gate_fail_arms"] = identity_gate_fail_arms
        analysis["death_faces"] = sorted(death_faces)
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r236.log(
            f"R245-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_arm_order={json.dumps(r236.EXECUTED_ARM_ORDER)}"
        )
        r236.log(
            f"R245-RESULT {json.dumps({'status': status, 'error': error, 'completion_reason': completion_reason, 'elapsed_s': elapsed, 'actual_arms': len(runs), 'board_complete': board_complete, 'graded_round': evaluation['graded_round']}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
