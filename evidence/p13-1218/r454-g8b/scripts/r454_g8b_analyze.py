#!/usr/bin/env python3
"""Recompute Gate 8B same-context SUB, DB, and M1 statistics."""

import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("R454_G8B_ROOT", str(Path(__file__).resolve().parents[1])))
RAW = Path(os.environ.get("R454_G8B_RAW", str(ROOT)))
FACES = ("phi4-mini", "mistral-7b")
WINDOWS = (128, 256, 512)
ARMS = ("SUB", "DB", "M1")
GATE8_GAP = {"phi4-mini": 0.28043463611691877, "mistral-7b": 0.32867352585594034}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def ols(x, y):
    xbar = statistics.mean(x)
    ybar = statistics.mean(y)
    denominator = sum((value - xbar) ** 2 for value in x)
    if denominator == 0:
        raise ValueError("zero OLS denominator")
    slope = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / denominator
    return slope, ybar - slope * xbar


def median(values):
    return statistics.median(values) if values else None


def result_path(face, window, arm, rep):
    return (
        RAW / face / f"window{window}" / arm / f"rep{rep}" / f"{face}-unprofiled.json"
    )


def read_arm(face, window, arm, rep):
    path = result_path(face, window, arm, rep)
    data = json.loads(path.read_text())
    steady = [r for r in data.get("reps", []) if not r.get("cold") and "error" not in r]
    if len(steady) != 1:
        raise ValueError(f"expected one steady record: {path}")
    return {
        "path": path,
        "data": data,
        "record": steady[0],
        "valid": bool(data.get("gate8b_valid")),
        "md5": md5(path),
        "log_md5": md5(path.parent / "log"),
    }


def read_row(face, window, rep):
    arms = {arm: read_arm(face, window, arm, rep) for arm in ARMS}
    base = arms["SUB"]
    record = base["record"]
    required = (
        "decode_wall_ms",
        "board_direct_decode_wall_ms",
        "direct_decode_wall_ms",
        "full_wall_ms",
        "prefill_wall_ms",
    )
    if any(record.get(key) is None for key in required):
        raise ValueError(f"missing Gate 8B timing field: {base['path']}")
    steps = window - 1
    return {
        "face": face,
        "window": window,
        "rep": rep,
        "steps": steps,
        "valid": all(item["valid"] for item in arms.values()),
        "arm_files": {
            arm: str(item["path"].relative_to(RAW)) for arm, item in arms.items()
        },
        "arm_md5": {arm: item["md5"] for arm, item in arms.items()},
        "log_md5": {arm: item["log_md5"] for arm, item in arms.items()},
        "algorithm_blob": base["data"].get("selected_algorithm_blob"),
        "algorithm_blob_status": base["data"].get("algorithm_blob_status"),
        "algorithm_observation_count": len(
            base["data"].get("algorithm_observations", [])
        ),
        "decode_algorithm_observation_count": sum(
            item.get("M") == "1"
            for item in base["data"].get("algorithm_observations", [])
        ),
        "recipe": base["data"].get("batched_recipe"),
        "output_checks": base["data"].get("gate8b_output_checks", {}),
        "output_stream": base["data"].get("output_gate", {}).get("stream_sha"),
        "output_logits": base["data"].get("output_gate", {}).get("logits_sha256"),
        "prefill_wall_ms": record["prefill_wall_ms"],
        "full_wall_ms": record["full_wall_ms"],
        "subtracted_wall_ms": record["decode_wall_ms"],
        "db_wall_ms": record["board_direct_decode_wall_ms"],
        "m1_wall_ms": record["direct_decode_wall_ms"],
        "subtracted_ms_per_token": record["decode_wall_ms"] / steps,
        "db_ms_per_token": record["board_direct_decode_wall_ms"] / steps,
        "m1_ms_per_token": record["direct_decode_wall_ms"] / steps,
        "full_ms_per_token": record["full_wall_ms"] / steps,
    }


def mode_labels(rows, key):
    values = [row[key] for row in rows]
    minimum = min(values)
    labels = ["slow" if value > 1.10 * minimum else "fast" for value in values]
    return labels, labels.count("slow") / len(labels)


def main():
    rows = [
        read_row(face, window, rep)
        for face in FACES
        for window in WINDOWS
        for rep in range(2)
    ]
    cells = {}
    for face in FACES:
        cells[face] = {}
        for window in WINDOWS:
            cell_rows = [
                row for row in rows if row["face"] == face and row["window"] == window
            ]
            for arm, key in (
                ("SUB", "subtracted_ms_per_token"),
                ("DB", "db_ms_per_token"),
                ("M1", "m1_ms_per_token"),
            ):
                labels, rate = mode_labels(cell_rows, key)
                for row, label in zip(cell_rows, labels):
                    row[f"{arm.lower()}_mode"] = label
                cell_rows[0][f"{arm.lower()}_mode_rate"] = rate
            cells[face][window] = {
                "rows": cell_rows,
                "median_subtracted_ms_per_token": median(
                    [row["subtracted_ms_per_token"] for row in cell_rows]
                ),
                "median_db_ms_per_token": median(
                    [row["db_ms_per_token"] for row in cell_rows]
                ),
                "median_m1_ms_per_token": median(
                    [row["m1_ms_per_token"] for row in cell_rows]
                ),
                "algorithm_blobs": sorted(
                    {
                        row["algorithm_blob"]
                        for row in cell_rows
                        if row["algorithm_blob"]
                    }
                ),
                "algorithm_status_counts": dict(
                    Counter(row["algorithm_blob_status"] for row in cell_rows)
                ),
                "decode_algorithm_observation_count": sum(
                    row["decode_algorithm_observation_count"] for row in cell_rows
                ),
            }
    face_results = {}
    all_run_digests = []
    for face in FACES:
        pairs = []
        for rep in range(2):
            cell_rows = [cells[face][window]["rows"][rep] for window in WINDOWS]
            steps = [window - 1 for window in WINDOWS]
            sub_walls = [row["subtracted_wall_ms"] for row in cell_rows]
            db_walls = [row["db_wall_ms"] for row in cell_rows]
            m1_walls = [row["m1_wall_ms"] for row in cell_rows]
            sub_slope, sub_intercept = ols(steps, sub_walls)
            db_slope, db_intercept = ols(steps, db_walls)
            m1_slope, m1_intercept = ols(steps, m1_walls)
            sub_at_512 = cell_rows[-1]["subtracted_ms_per_token"]
            pairs.append(
                {
                    "rep": rep,
                    "steps": steps,
                    "subtracted_walls_ms": sub_walls,
                    "db_walls_ms": db_walls,
                    "m1_walls_ms": m1_walls,
                    "sub_ols_slope_ms_per_token": sub_slope,
                    "db_ols_slope_ms_per_token": db_slope,
                    "m1_ols_slope_ms_per_token": m1_slope,
                    "sub_ols_intercept_ms": sub_intercept,
                    "db_ols_intercept_ms": db_intercept,
                    "m1_ols_intercept_ms": m1_intercept,
                    "sub_at_512_ms_per_token": sub_at_512,
                    "primary_difference_sub_at_512_minus_db_slope_ms_per_token": sub_at_512
                    - db_slope,
                    "sub_slope_minus_db_slope_ms_per_token": sub_slope - db_slope,
                    "m1_gap_sub_at_512_minus_m1_slope_ms_per_token": sub_at_512
                    - m1_slope,
                }
            )
        differences = [
            pair["primary_difference_sub_at_512_minus_db_slope_ms_per_token"]
            for pair in pairs
        ]
        m1_gaps = [
            pair["m1_gap_sub_at_512_minus_m1_slope_ms_per_token"] for pair in pairs
        ]
        effect = median(differences)
        m1_effect = median(m1_gaps)
        bar = (
            3 * statistics.stdev(differences) / math.sqrt(len(differences))
            if len(differences) > 1
            else 0.0
        )
        m1_bar = (
            3 * statistics.stdev(m1_gaps) / math.sqrt(len(m1_gaps))
            if len(m1_gaps) > 1
            else 0.0
        )
        m1_divergence = abs(m1_effect - GATE8_GAP[face]) > m1_bar
        if m1_divergence:
            verdict = "M1_DIVERGENCE"
        elif bar > abs(effect):
            verdict = "UNMEASURABLE_AT_THIS_COST"
        elif abs(effect) <= bar:
            verdict = "RULER_STANDS"
        elif effect > 0:
            verdict = "SUB_BIAS_GENUINE_LONG_CONTEXT"
        else:
            verdict = "SUB_CONSERVATIVE_BIAS"
        face_results[face] = {
            "valid_processes": sum(row["valid"] for row in rows if row["face"] == face),
            "expected_processes": 18,
            "cells": cells[face],
            "replicate_pairs": pairs,
            "primary": {
                "median_paired_difference_ms_per_token": effect,
                "difference_values_ms_per_token": differences,
                "sample_sd_ms_per_token": (
                    statistics.stdev(differences) if len(differences) > 1 else 0.0
                ),
                "three_se_bar_ms_per_token": bar,
                "bar_formula": "3 * sample_SD(two replicate-paired differences) / sqrt(2)",
                "median_sub_at_512_minus_db_slope_ms_per_token": effect,
                "median_sub_slope_minus_db_slope_ms_per_token": median(
                    [pair["sub_slope_minus_db_slope_ms_per_token"] for pair in pairs]
                ),
                "median_m1_gap_ms_per_token": m1_effect,
                "gate8_reference_gap_ms_per_token": GATE8_GAP[face],
                "m1_three_se_bar_ms_per_token": m1_bar,
                "m1_divergence": m1_divergence,
                "verdict": verdict,
                "unmeasurable_override": bar > abs(effect),
            },
        }
    for face in FACES:
        for window in WINDOWS:
            for arm in ARMS:
                for rep in range(2):
                    item = read_arm(face, window, arm, rep)
                    all_run_digests.append(
                        {
                            "run": str(item["path"].relative_to(RAW)),
                            "face": face,
                            "window": window,
                            "arm": arm,
                            "rep": rep,
                            "valid": item["valid"],
                            "result_md5": item["md5"],
                            "log_md5": item["log_md5"],
                        }
                    )
    valid_count = sum(item["valid"] for item in all_run_digests)
    result = {
        "gate": "R454 Gate 8B same-context decode control",
        "diagnostic_processes": len(all_run_digests),
        "valid_processes": valid_count,
        "complete": valid_count == len(all_run_digests) == 36,
        "process_design": "12 OS processes; each contains SUB, DB, and M1 with two cold/steady records; 36 arm-labelled result files",
        "cold_policy": "rep0 retained and labelled cold; rep1 steady; two processes per cell",
        "mode_rule": "descriptive only: per-token value > 1.10 * cell minimum is slow; rates stay out of the statistic",
        "algorithm_audit": {
            "decode_algorithm_observations": sum(
                row["decode_algorithm_observation_count"] for row in rows
            ),
            "cells_with_multiple_prefill_blobs": [
                {
                    "face": face,
                    "window": window,
                    "blobs": cells[face][window]["algorithm_blobs"],
                }
                for face in FACES
                for window in WINDOWS
                if len(cells[face][window]["algorithm_blobs"]) > 1
            ],
            "paired_void_status": "NO_AUTOMATIC_VOID",
        },
        "faces": face_results,
        "operator_ruler_decision_required": True,
        "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
        "board_edited": False,
        "answer_key_repinned": False,
        "score_pass_claimed": False,
        "merge_claimed": False,
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "RUN-DIGESTS.json").write_text(
        json.dumps(
            {"run_count": len(all_run_digests), "runs": all_run_digests},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    session_path = Path(
        os.environ.get("R454_G8B_SESSION_LOG", str(ROOT / "session.log"))
    )
    if session_path.exists():
        with session_path.open("a") as handle:
            for face in FACES:
                for window in WINDOWS:
                    cell = cells[face][window]
                    handle.write(
                        "R454_G8B_MODE face=%s window=%s sub_slow=%d db_slow=%d m1_slow=%d algorithm_blobs=%s\n"  # noqa: UP031
                        % (
                            face,
                            window,
                            round(cell["rows"][0]["sub_mode_rate"] * 2),
                            round(cell["rows"][0]["db_mode_rate"] * 2),
                            round(cell["rows"][0]["m1_mode_rate"] * 2),
                            ",".join(cell["algorithm_blobs"]) or "NOT_LOGGED",
                        )
                    )
                primary = face_results[face]["primary"]
                handle.write(
                    "R454_G8B_FACE face={} verdict={} difference_ms_per_token={:.9f} bar_ms_per_token={:.9f} m1_gap_ms_per_token={:.9f} m1_bar_ms_per_token={:.9f}\n".format(
                        face,
                        primary["verdict"],
                        primary["median_paired_difference_ms_per_token"],
                        primary["three_se_bar_ms_per_token"],
                        primary["median_m1_gap_ms_per_token"],
                        primary["m1_three_se_bar_ms_per_token"],
                    )
                )
    summary = {face: item["primary"] for face, item in face_results.items()}
    summary["valid_processes"] = valid_count
    summary["complete"] = result["complete"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
