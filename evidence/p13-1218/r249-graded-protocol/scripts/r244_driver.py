#!/usr/bin/env python3
"""R244 paired two-region, two-wheel, seven-face board."""

import fcntl
import importlib.util
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AHOME = Path(os.environ.get("AHOME", "/home/" + "and" + "ryo"))
os.environ.setdefault("AHOME", str(AHOME))
os.environ.setdefault("R236_CANDIDATE_REPO", "/var/tmp/r230-lane")
os.environ.setdefault("R236_CANDIDATE_PYROOT", "/var/tmp/r230-lane/python")
os.environ.setdefault("R236_CONTROL_REPO", str(AHOME / "r72-pr-control-20261222"))
os.environ.setdefault("R236_CONTROL_PYROOT", str(AHOME / "r72-pr-target-20261221"))

spec = importlib.util.spec_from_file_location(
    "r244_r236_base", SCRIPT_DIR / "r236_driver.py"
)
r236 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r236)

ROOT = Path(os.environ.get("R244_RUN_ROOT", "/var/tmp/r244-runs"))
PROBES = {
    "A": Path(
        os.environ.get(
            "R244_PROBE_A",
            str(
                AHOME / "r40r-denominator-board-20261222-attempt3/scripts/r115_probe.py"
            ),
        )
    ),
    "B": Path(
        os.environ.get(
            "R244_PROBE_B",
            str(
                AHOME / "r40r-denominator-board-20261222-attempt3/scripts/r70_probe.py"
            ),
        )
    ),
}
PROBE_MD5 = {
    "A": "827fc065c4d507d7549af16a45b98846",
    "B": "5d146fba2cac726ffa50c913740d6821",
}
WRAPPER = Path(
    os.environ.get(
        "R244_WRAPPER",
        str(
            AHOME
            / "r40r-denominator-board-20261222-attempt3/scripts/prompt_override_runner.py"
        ),
    )
)
BANKED_FILE = Path(
    os.environ.get("R244_BANKED_FILE", str(SCRIPT_DIR.parent / "banked-board.json"))
)
r236.ROOT = ROOT
r236.PROBE = PROBES["A"]
r236.WRAPPER = WRAPPER
r236.BANKED_FILE = BANKED_FILE
r236.CAP_S = float(os.environ.get("R244_CAP_S", "300"))
r236.ARM_BOUND_S = float(os.environ.get("R244_ARM_BOUND_S", "90"))
r236.REPS = 22
r236.STEADY_REQUIRED = 21
LABEL_WINDOW = {}


def arm_specs():
    specs = [
        {
            "label": "warmup-control-window-B-phi4-mini",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "warm-up",
            "reps": 4,
            "steady_required": 3,
            "discarded": True,
            "window": "B",
        }
    ]
    pair_index = 0
    for face in r236.FACES:
        for window in ("A", "B"):
            order = (
                ("candidate", "control")
                if pair_index % 2 == 0
                else ("control", "candidate")
            )
            for arm in order:
                specs.append(
                    {
                        "label": f"{arm}-window-{window}-{face}",
                        "arm": arm,
                        "face": face,
                        "phase": "paired",
                        "reps": 22,
                        "steady_required": 21,
                        "window": window,
                    }
                )
            pair_index += 1
    specs.append(
        {
            "label": "closing-control-window-A-phi4-mini",
            "arm": "control",
            "face": "phi4-mini",
            "phase": "final-control",
            "reps": 22,
            "steady_required": 21,
            "window": "A",
        }
    )
    if len(specs) != 30:
        raise RuntimeError("R244_ARM_SPEC_COUNT")
    LABEL_WINDOW.clear()
    LABEL_WINDOW.update({item["label"]: item["window"] for item in specs})
    return specs


r236.arm_specs = arm_specs


def window_for_label(label):
    if label in LABEL_WINDOW:
        return LABEL_WINDOW[label]
    if "-window-A-" in label:
        return "A"
    if "-window-B-" in label:
        return "B"
    raise RuntimeError(f"R244_WINDOW_UNKNOWN label={label}")


original_base_env = r236.base_env


def base_env(config, face, label, reps):
    env = original_base_env(config, face, label, reps)
    window = window_for_label(label)
    env.update(
        {
            "R40R_PROBE_PATH": str(PROBES[window]),
            "R115_TIMER_ARM": "1" if window == "A" else "0",
            "R89_PYROOT": str(
                AHOME / ".venvs/mlx-rocm-p13/lib/python3.14/site-packages"
            ),
            "R244_LABEL": label,
            "R244_REGION": window,
        }
    )
    return env


r236.base_env = base_env
original_command_for = r236.command_for


def command_for(spec):
    resolved = original_command_for(spec)
    window = spec["window"]
    resolved.update(
        {
            "window": window,
            "region": window,
            "driver": str(PROBES[window]),
            "driver_md5": r236.md5_file(PROBES[window]),
        }
    )
    return resolved


r236.command_for = command_for
original_invoke = r236.invoke


def invoke(spec, order_index):
    record = original_invoke(spec, order_index)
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
        f"R244-ARM-REGION label={spec['label']} region={window} driver={PROBES[window]} driver_md5={record['driver_md5']} walls_ms={json.dumps(walls)} outlier_count={len(outliers)}"
    )
    return record


r236.invoke = invoke


def comparison(face, window, pair):
    control = next(item for item in pair if item["arm"] == "control")
    candidate = next(item for item in pair if item["arm"] == "candidate")
    banked = r236.BANKED["faces"][face]
    measured = all(isinstance(item.get("median_ms"), (int, float)) for item in pair)
    control_median = control.get("median_ms") if measured else "NOT_RUN"
    candidate_median = candidate.get("median_ms") if measured else "NOT_RUN"
    output_move = any(
        item.get("identity", {}).get("status") == "OUTPUT_MOVE" for item in pair
    )
    identity_bad = any(
        item.get("identity", {}).get("status")
        in ("IDENTITY_UNEVALUABLE", "IDENTITY_GATE_FAIL")
        for item in pair
    )
    deaths = control.get("death_list", []) + candidate.get("death_list", [])
    incomplete = [item["label"] for item in pair if not item.get("complete_arm")]
    if deaths:
        pair_status = "DEATH"
    elif incomplete or identity_bad:
        pair_status = "UNVERIFIED"
    elif output_move:
        pair_status = "OUTPUT_MOVE"
    elif measured:
        pair_status = "MEASURED"
    else:
        pair_status = "UNVERIFIED"
    return {
        "face": face,
        "window": window,
        "executed_order": [item["arm"] for item in pair],
        "control_median_ms": control_median,
        "candidate_median_ms": candidate_median,
        "candidate_minus_control_delta_ms": (
            candidate_median - control_median if measured else "NOT_RUN"
        ),
        "banked_window_A_wall_ms": (
            banked["banked_wall_ms"] if window == "A" else "NOT_APPLICABLE"
        ),
        "control_spread_ms": control.get("spread_ms"),
        "candidate_spread_ms": candidate.get("spread_ms"),
        "control_outlier_count": control.get("outlier_count"),
        "candidate_outlier_count": candidate.get("outlier_count"),
        "control_steady_n": control.get("steady_n"),
        "candidate_steady_n": candidate.get("steady_n"),
        "control_identity": control.get("identity", {}).get("status"),
        "candidate_identity": candidate.get("identity", {}).get("status"),
        "control_logits_sha256": control.get("logits_sha256"),
        "candidate_logits_sha256": candidate.get("logits_sha256"),
        "banked_logits_sha256": banked["logits_sha256"],
        "candidate_reproduces_banked_logits": candidate.get("logits_sha256")
        == banked["logits_sha256"],
        "death_list": deaths,
        "incomplete_arms": incomplete,
        "wall_quote_status": (
            "NO_WALL_QUOTE_OUTPUT_MOVE"
            if output_move
            else ("MEASURED" if measured else "NOT_RUN")
        ),
        "pair_status": pair_status,
        "cross_window": "NOT_APPLICABLE_WITHIN_REGION",
    }


def window_a_band(face):
    if face == "phi4-mini":
        return (131.9404, 138.8661)
    bank = r236.BANKED["faces"][face]["banked_wall_ms"]
    return (bank * 0.98, bank * 1.02)


def find_run(runs, face, arm, window, phase="paired"):
    return next(
        (
            item
            for item in runs
            if item.get("face") == face
            and item.get("arm") == arm
            and item.get("window") == window
            and item.get("phase") == phase
        ),
        None,
    )


def evaluate_session(runs):
    control_bands = []
    for face in r236.FACES:
        control = find_run(runs, face, "control", "A")
        low, high = window_a_band(face)
        median = control.get("median_ms") if control else "NOT_RUN"
        in_band = isinstance(median, (int, float)) and low <= median <= high
        control_bands.append(
            {
                "face": face,
                "low_ms": low,
                "high_ms": high,
                "control_median_ms": median,
                "in_band": in_band,
                "control_label": control.get("label") if control else None,
            }
        )
    publishable = all(item["in_band"] for item in control_bands)
    output_move_faces = sorted(
        {
            item["face"]
            for item in runs
            if item.get("identity", {}).get("status") == "OUTPUT_MOVE"
        }
    )
    gated = find_run(runs, "phi4-mini", "candidate", "A")
    gated_median = gated.get("median_ms") if gated else "NOT_RUN"
    gated_identity = gated.get("identity", {}).get("status") if gated else "NOT_RUN"
    reads = {}
    if not isinstance(gated_median, (int, float)) or gated_identity == "OUTPUT_MOVE":
        primary = "E_OUTPUT_MOVE_OR_UNVERIFIED"
        for name in ("a", "b", "c"):
            reads[name] = {"condition_met": False, "outcome": "NO_WALL_QUOTE"}
    elif gated_median <= 127.2232:
        primary = "A_GATE_MET"
        reads = {
            "a": {"condition_met": True, "outcome": "GATE_MET"},
            "b": {"condition_met": False, "outcome": "NOT_MET"},
            "c": {"condition_met": False, "outcome": "NOT_MET"},
        }
    elif gated_median < 134.6331:
        primary = "B_PARTIAL_GAIN"
        reads = {
            "a": {"condition_met": False, "outcome": "NOT_MET"},
            "b": {"condition_met": True, "outcome": "PARTIAL_GAIN"},
            "c": {"condition_met": False, "outcome": "NOT_MET"},
        }
    else:
        primary = "C_BRANCH_ITEM"
        reads = {
            "a": {"condition_met": False, "outcome": "NOT_MET"},
            "b": {"condition_met": False, "outcome": "NOT_MET"},
            "c": {"condition_met": True, "outcome": "BRANCH_ITEM"},
        }
    reads["d"] = {
        "condition_met": not publishable,
        "outcome": "MILLISECONDS_ONLY" if not publishable else "NOT_MET",
    }
    reads["e"] = {
        "condition_met": bool(output_move_faces),
        "outcome": "OUTPUT_MOVE" if output_move_faces else "PASS",
        "faces": output_move_faces,
    }
    closing = find_run(runs, "phi4-mini", "control", "A", "final-control")
    paired_control = find_run(runs, "phi4-mini", "control", "A")
    closing_flatness = {"status": "NOT_RUN"}
    if (
        closing
        and paired_control
        and all(
            isinstance(item.get("median_ms"), (int, float))
            for item in (closing, paired_control)
        )
    ):
        closing_flatness = {
            "status": "MEASURED",
            "paired_control_median_ms": paired_control["median_ms"],
            "closing_control_median_ms": closing["median_ms"],
            "difference_ms": closing["median_ms"] - paired_control["median_ms"],
            "closing_outlier_count": closing.get("outlier_count"),
            "never_averaged": True,
        }
    cross_window = []
    for face in r236.FACES:
        a = find_run(runs, face, "candidate", "A")
        b = find_run(runs, face, "candidate", "B")
        if (
            a
            and b
            and all(isinstance(item.get("median_ms"), (int, float)) for item in (a, b))
        ):
            cross_window.append(
                {
                    "face": face,
                    "window_A_candidate_ms": a["median_ms"],
                    "window_B_candidate_ms": b["median_ms"],
                    "delta_ms": b["median_ms"] - a["median_ms"],
                    "verdict": "CROSS_WINDOW_NO_VERDICT",
                }
            )
    return {
        "percentage_publishable": publishable,
        "session_label": (
            "PERCENTAGE_PUBLISHABLE" if publishable else "MILLISECONDS_ONLY"
        ),
        "control_bands": control_bands,
        "output_move_faces": output_move_faces,
        "gated_face": "phi4-mini",
        "gated_window": "A",
        "gated_candidate_median_ms": gated_median,
        "gated_candidate_identity": gated_identity,
        "primary_read": primary,
        "reads": reads,
        "closing_control_flatness": closing_flatness,
        "cross_window_readings": cross_window,
        "percentage": "NOT_RUN",
        "anchor_percentage": "NOT_RUN",
    }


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
    run_plan = {
        "start_iso": r236.START_ISO,
        "cap_s": r236.CAP_S,
        "arm_bound_s": r236.ARM_BOUND_S,
        "session_abort": "FIRST_FAILED_ARM",
        "memory_floor_bytes": r236.MEMORY_FLOOR_BYTES,
        "occupant_scope": "TARGET_CARD_ONLY",
        "faces": r236.FACES,
        "expected_arms": len(specs),
        "arm_specs": specs,
        "warmup": "DISCARDED_4_REPS_3_STEADY",
        "paired_arms": "22_REPS_21_STEADY_PER_ARM",
        "closing_control": "WINDOW_A_PHI4_MINI_22_REPS_21_STEADY_SEPARATE",
        "control_wheel": r236.CONTROL_WHEEL,
        "control_head": r236.CONTROL_HEAD,
        "candidate_wheel": r236.CANDIDATE_WHEEL,
        "candidate_build_head": r236.CANDIDATE_BUILD_HEAD,
        "candidate_probe_head": r236.CANDIDATE_PROBE_HEAD,
        "probe_md5": PROBE_MD5,
        "wrapper_md5": r236.md5_file(WRAPPER),
        "window_a_band_policy": "PHI4_EXPLICIT_131.9404-138.8661; OTHER_FACES_BANK_MEAN_PLUS_MINUS_2_PERCENT",
        "decode": "FROZEN",
        "percentage": "NOT_RUN",
        "cause_line": "CAUSE=UNNAMED",
    }
    (ROOT / "run-plan.json").write_text(
        json.dumps(run_plan, indent=2, sort_keys=True) + "\n"
    )
    r236.log(f"R244-PARSER-SELFTEST {json.dumps(parser_report, sort_keys=True)}")
    dry = r236.dry_run(parser_report)
    (ROOT / "dry-run.json").write_text(json.dumps(dry, indent=2, sort_keys=True) + "\n")
    if dry["status"] != "PASS":
        analysis = {
            "status": dry["status"],
            "error": dry["error"],
            "session_started": False,
            "dry_run": dry,
            "parser_self_test": parser_report,
            "runs": [],
            "percentage": "NOT_RUN",
            "decode": "FROZEN",
            "anchors": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "pr": "UNCHANGED",
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r236.log(
            f"R244-RESULT {json.dumps({'status': analysis['status'], 'error': analysis['error'], 'session_started': False}, sort_keys=True)}"
        )
        return 1
    if os.environ.get("R244_DRY_RUN_ONLY") == "1":
        analysis = {
            "status": "DRY_RUN_PASS",
            "session_started": False,
            "dry_run": dry,
            "parser_self_test": parser_report,
            "runs": [],
            "expected_arms": len(specs),
            "percentage": "NOT_RUN",
            "decode": "FROZEN",
            "anchors": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "pr": "UNCHANGED",
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r236.log(f"R244-DRY-RUN-PASS arms={len(specs)}")
        return 0
    lock = (AHOME / "gpu.lock.1").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("GPU_LOCK")
        lock.write("r244-region-paired-board\n")
        lock.flush()
        r236.log(
            f"R244-SESSION-START iso={r236.START_ISO} cap_s={r236.CAP_S} arm_bound_s={r236.ARM_BOUND_S} arms={len(specs)} first_failed_arm_abort=true"
        )
        runs, pairs = [], []
        pair_map = {}
        failed_arms, refused_arms, identity_gate_fail_arms, death_faces = (
            [],
            [],
            [],
            set(),
        )
        stop_reason = None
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
            if spec["phase"] == "paired":
                key = (record["face"], record["window"])
                pair_map.setdefault(key, []).append(record)
                if len(pair_map[key]) == 2:
                    summary = comparison(
                        record["face"], record["window"], pair_map[key]
                    )
                    pairs.append(summary)
                    r236.log(f"R244-FACE-SUMMARY {json.dumps(summary, sort_keys=True)}")
            if record.get("failed_arm") or not record.get("complete_arm"):
                failed_arms.append(record["label"])
                stop_reason = f"FIRST_FAILED_ARM:{record['label']}"
            if stop_reason:
                break
        evaluation = evaluate_session(runs)
        board_complete = (
            len(runs) == len(specs)
            and len(pairs) == 14
            and not stop_reason
            and not failed_arms
            and not refused_arms
            and not identity_gate_fail_arms
            and not death_faces
        )
        status = "COMPLETE" if board_complete else "GATE_FAIL"
        done_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        elapsed = time.monotonic() - r236.START_MONO
        analysis = {
            "status": status,
            "error": stop_reason,
            "session_started": True,
            "session": {
                "start_iso": r236.START_ISO,
                "done_iso": done_iso,
                "elapsed_s": elapsed,
                "executed_arm_order": r236.EXECUTED_ARM_ORDER,
            },
            "runs": runs,
            "face_pairs": pairs,
            "failed_arms": failed_arms,
            "refused_arms": refused_arms,
            "identity_gate_fail_arms": identity_gate_fail_arms,
            "death_faces": sorted(death_faces),
            "session_gate": evaluation,
            "dry_run": dry,
            "parser_self_test": parser_report,
            "expected_arms": len(specs),
            "actual_arms": len(runs),
            "board_complete": board_complete,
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
            "session_abort": "FIRST_FAILED_ARM",
        }
        (ROOT / "analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        )
        r236.log(
            f"R244-SESSION-DONE iso={done_iso} elapsed_s={elapsed:.6f} executed_arm_order={json.dumps(r236.EXECUTED_ARM_ORDER)}"
        )
        r236.log(
            f"R244-RESULT {json.dumps({'status': status, 'error': stop_reason, 'elapsed_s': elapsed, 'actual_arms': len(runs), 'board_complete': board_complete, 'session_label': evaluation['session_label'], 'primary_read': evaluation['primary_read']}, sort_keys=True)}"
        )
        return 0 if status == "COMPLETE" else 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
