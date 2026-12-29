#!/usr/bin/env python3
"""Publish Gate 8B under RULING-4522 without changing the launched analyzer."""

import hashlib
import json
import os
import statistics
from pathlib import Path

ROOT = Path(os.environ.get("R454_G8B_ROOT", str(Path(__file__).resolve().parents[1])))
RAW = ROOT / "raw-attempt2"
FACES = ("phi4-mini", "mistral-7b")
WINDOWS = (128, 256, 512)
ARMS = ("SUB", "DB", "M1")
GATE8_GAP = {"phi4-mini": 0.28043463611691877, "mistral-7b": 0.32867352585594034}
LAUNCHED = {
    "runner": "bbc91c723138c190f58769b1f51ca830",
    "finalizer": "1b3476537419de306ab647f14dc3ff1d",
    "probe": "b86045e773dbdba156fcedf48ddbbed1",
    "analyzer": "cd8ec7cbc3840ab3f2844751ea7ce654",
}
SCRIPT_NAMES = {
    "runner": "r454_g8b.sh",
    "finalizer": "r454_g8b_finalize.py",
    "probe": "r454_g8b_probe.py",
    "analyzer": "r454_g8b_analyze.py",
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def ols(x, y):
    xbar = statistics.mean(x)
    ybar = statistics.mean(y)
    denominator = sum((value - xbar) ** 2 for value in x)
    slope = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / denominator
    return slope


def median(values):
    return statistics.median(values)


def arm_path(face, window, arm, rep):
    return (
        RAW / face / f"window{window}" / arm / f"rep{rep}" / f"{face}-unprofiled.json"
    )


def read_row(face, window, rep):
    arms = {}
    for arm in ARMS:
        path = arm_path(face, window, arm, rep)
        data = json.loads(path.read_text())
        steady = [
            r for r in data.get("reps", []) if not r.get("cold") and "error" not in r
        ]
        if len(steady) != 1 or not data.get("gate8b_valid"):
            raise ValueError(f"invalid arm record: {path}")
        arms[arm] = (path, data, steady[0])
    record = arms["SUB"][2]
    required = (
        "decode_wall_ms",
        "board_direct_decode_wall_ms",
        "direct_decode_wall_ms",
    )
    if any(record.get(key) is None for key in required):
        raise ValueError(f"missing timing field: {arms['SUB'][0]}")
    steps = window - 1
    return {
        "face": face,
        "window": window,
        "rep": rep,
        "steps": steps,
        "sub_wall": record["decode_wall_ms"],
        "db_wall": record["board_direct_decode_wall_ms"],
        "m1_wall": record["direct_decode_wall_ms"],
        "sub_at_window": record["decode_wall_ms"] / steps,
        "db_at_window": record["board_direct_decode_wall_ms"] / steps,
        "m1_at_window": record["direct_decode_wall_ms"] / steps,
        "valid": True,
        "algorithm_observations": arms["SUB"][1].get("algorithm_observations", []),
        "output_checks": arms["SUB"][1].get("gate8b_output_checks", {}),
    }


def comparison(name, pairs):
    values = [pair[name] for pair in pairs]
    effect = median(values)
    bar = 1.5 * abs(values[0] - values[1])
    return {
        "comparison": name,
        "difference_values_ms_per_token": values,
        "median_difference_ms_per_token": effect,
        "replicate_closeness_bar_ms_per_token": bar,
        "bar_formula": "1.5 * abs(d1 - d2) for n=2",
        "bar_meaning": "REPLICATE_CLOSENESS_NOT_SIGNIFICANCE",
        "unmeasurable_at_this_cost": bar > abs(effect),
        "direction": "POSITIVE" if effect > 0 else "NEGATIVE" if effect < 0 else "ZERO",
    }


def main():
    rows = [
        read_row(face, window, rep)
        for face in FACES
        for window in WINDOWS
        for rep in range(2)
    ]
    faces = {}
    for face in FACES:
        pairs = []
        for rep in range(2):
            selected = [
                row for row in rows if row["face"] == face and row["rep"] == rep
            ]
            selected.sort(key=lambda row: row["window"])
            steps = [row["steps"] for row in selected]
            sub_slope = ols(steps, [row["sub_wall"] for row in selected])
            db_slope = ols(steps, [row["db_wall"] for row in selected])
            m1_slope = ols(steps, [row["m1_wall"] for row in selected])
            sub_at_512 = selected[-1]["sub_at_window"]
            pairs.append(
                {
                    "rep": rep,
                    "SUB-DB": sub_at_512 - db_slope,
                    "DB-M1": db_slope - m1_slope,
                    "SUB-M1": sub_at_512 - m1_slope,
                    "sub_ols_slope_ms_per_token": sub_slope,
                    "db_ols_slope_ms_per_token": db_slope,
                    "m1_ols_slope_ms_per_token": m1_slope,
                    "sub_at_512_ms_per_token": sub_at_512,
                }
            )
        comparisons = {
            name: comparison(name, pairs) for name in ("SUB-DB", "DB-M1", "SUB-M1")
        }
        sub_db = comparisons["SUB-DB"]
        sub_m1 = comparisons["SUB-M1"]
        m1_divergence = (
            abs(sub_m1["median_difference_ms_per_token"] - GATE8_GAP[face])
            > sub_m1["replicate_closeness_bar_ms_per_token"]
        )
        if m1_divergence:
            verdict = "M1_DIVERGENCE"
            ruler_conclusion = "NO_RULER_CONCLUSION"
        elif sub_db["unmeasurable_at_this_cost"]:
            verdict = "UNMEASURABLE_AT_THIS_COST"
            ruler_conclusion = "NO_RULER_CONCLUSION"
        elif (
            abs(sub_db["median_difference_ms_per_token"])
            <= sub_db["replicate_closeness_bar_ms_per_token"]
        ):
            verdict = "RULER_STANDS"
            ruler_conclusion = "KEEP_GRADED_RULER"
        elif sub_db["median_difference_ms_per_token"] > 0:
            verdict = "SUB_BIAS_BOUNDARY_PATH"
            ruler_conclusion = "OPERATOR_DECISION_REQUIRED"
        else:
            verdict = "SUB_CONSERVATIVE_BOUNDARY_PATH"
            ruler_conclusion = "OPERATOR_DECISION_REQUIRED"
        faces[face] = {
            "valid_arm_files": sum(row["valid"] for row in rows if row["face"] == face)
            * 3,
            "expected_arm_files": 18,
            "replicate_pairs": pairs,
            "comparisons": comparisons,
            "m1_divergence": m1_divergence,
            "gate8_reference_gap_ms_per_token": GATE8_GAP[face],
            "publication_verdict": verdict,
            "ruler_conclusion": ruler_conclusion,
            "mechanism": "BOUNDARY/PATH",
        }
    arm_files = sorted(RAW.glob("*/*/*/*/*.json"))
    log_files = sorted(RAW.glob("*/*/*/*/log"))
    session_text = (RAW / "session.log").read_text()
    os_processes = session_text.count("R454_G8B_PROCESS_START")
    launcher = {}
    for name, expected in LAUNCHED.items():
        path = ROOT / "scripts" / SCRIPT_NAMES[name]
        actual = md5(path)
        launcher[name] = {
            "launched_md5": expected,
            "committed_md5": actual,
            "match": actual == expected,
        }
    if not all(item["match"] for item in launcher.values()):
        raise SystemExit("launcher digest mismatch")
    if len(arm_files) != 36 or len(log_files) != 36 or os_processes != 12:
        raise SystemExit(
            f"count mismatch: arm_files={len(arm_files)} logs={len(log_files)} os_processes={os_processes}"
        )
    launched_analysis = json.loads((RAW / "analysis.json").read_text())
    result = {
        "gate": "R454 Gate 8B same-context decode control",
        "gate8_verdict_standing": "RULER_PESSIMISTIC_AT_BOARD_SCALE",
        "publication_rules": "RULING-4522: three pairwise comparisons; BOUNDARY/PATH mechanism only; n=2 bar is replicate closeness, not significance",
        "attempts": {
            "attempt1": {
                "start": "2026-12-26T03:44:30Z",
                "stop": "2026-12-26T03:45:04Z",
                "elapsed_s": 34,
                "os_processes": 2,
                "arm_files": 6,
                "disposition": "VOID_EXECUTION_DEFECT",
                "preserved_location": "raw-attempt1/",
            },
            "attempt2": {
                "start": "2026-12-26T03:45:28Z",
                "done": "2026-12-26T03:51:17Z",
                "elapsed_s": 349,
                "os_processes": os_processes,
                "arm_files": len(arm_files),
                "log_files": len(log_files),
                "session_bound_s": 900,
                "analysis_rc": 0,
            },
        },
        "file_count": {
            "os_processes": os_processes,
            "arm_result_files": len(arm_files),
            "arm_log_files": len(log_files),
        },
        "launcher_digests": launcher,
        "faces": faces,
        "decode_target_consequence": {
            "source": "RULING-4522",
            "operator_decode_board_target_pct": 80.0,
            "phi4-mini": {
                "graded_pct": 79.8552,
                "fast_pct": 81.9040,
                "crosses_target": True,
            },
            "mistral-7b": {
                "graded_pct": 83.3072,
                "fast_pct": 85.8700,
                "crosses_target": False,
            },
            "framing": "OPERATOR_DECODE_BOARD_TARGET_NOT_PR_GATE",
        },
        "algorithm_audit": launched_analysis.get("algorithm_audit", {}),
        "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
        "board_edited": False,
        "answer_key_repinned": False,
        "anchor_changed": False,
        "score_pass_claimed": False,
        "merge_claimed": False,
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "file_count": result["file_count"],
        "launcher_digests": launcher,
        "decode_target_consequence": result["decode_target_consequence"],
        "faces": {
            face: {
                "publication_verdict": item["publication_verdict"],
                "ruler_conclusion": item["ruler_conclusion"],
                "comparisons": item["comparisons"],
            }
            for face, item in faces.items()
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
