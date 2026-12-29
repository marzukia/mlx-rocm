#!/usr/bin/env python3
"""Recompute Gate 8 window slopes, subtracted figures, and the paired bar."""

import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("R454_G8_ROOT", str(Path(__file__).resolve().parents[1])))
RAW = Path(os.environ.get("R454_G8_RAW", str(ROOT / "raw")))
FACES = ("phi4-mini", "mistral-7b")
WINDOWS = (128, 256, 512)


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


def read_row(face, window, rep):
    directory = RAW / face / f"window{window}" / f"rep{rep}"
    result_path = directory / f"{face}-unprofiled.json"
    log_path = directory / "log"
    data = json.loads(result_path.read_text())
    steady = [
        record
        for record in data.get("reps", [])
        if not record.get("cold") and "error" not in record
    ]
    if len(steady) != 1:
        raise ValueError(f"expected one steady record: {result_path}")
    record = steady[0]
    required = (
        "decode_wall_ms",
        "direct_decode_wall_ms",
        "full_wall_ms",
        "prefill_wall_ms",
    )
    if any(record.get(key) is None for key in required):
        raise ValueError(f"missing timing field {required}: {result_path}")
    steps = window - 1
    return {
        "face": face,
        "window": window,
        "rep": rep,
        "result_path": str(result_path.relative_to(RAW)),
        "log_path": str(log_path.relative_to(RAW)),
        "result_md5": md5(result_path),
        "log_md5": md5(log_path),
        "valid": bool(data.get("gate8_valid", data.get("valid"))),
        "algorithm_blob": data.get("selected_algorithm_blob"),
        "algorithm_blob_status": data.get("algorithm_blob_status"),
        "algorithm_observation_count": len(data.get("algorithm_observations", [])),
        "selected_algorithm_shape": data.get("selected_algorithm_shape"),
        "decode_algorithm_observation_count": sum(
            item.get("M") == "1" for item in data.get("algorithm_observations", [])
        ),
        "recipe": data.get("batched_recipe"),
        "output_checks": data.get("gate8_output_checks", {}),
        "output_stream": data.get("output_gate", {}).get("stream_sha"),
        "output_logits": data.get("output_gate", {}).get("logits_sha256"),
        "prefill_wall_ms": record["prefill_wall_ms"],
        "full_wall_ms": record["full_wall_ms"],
        "subtracted_wall_ms": record["decode_wall_ms"],
        "direct_decode_wall_ms": record["direct_decode_wall_ms"],
        "subtracted_ms_per_token": record["decode_wall_ms"] / steps,
        "direct_ms_per_token": record["direct_decode_wall_ms"] / steps,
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
            direct_labels, direct_rate = mode_labels(cell_rows, "direct_ms_per_token")
            subtracted_labels, subtracted_rate = mode_labels(
                cell_rows, "subtracted_ms_per_token"
            )
            for row, direct_label, subtracted_label in zip(
                cell_rows, direct_labels, subtracted_labels
            ):
                row["direct_mode"] = direct_label
                row["subtracted_mode"] = subtracted_label
            cells[face][window] = {
                "rows": cell_rows,
                "median_subtracted_ms_per_token": median(
                    [row["subtracted_ms_per_token"] for row in cell_rows]
                ),
                "median_direct_ms_per_token": median(
                    [row["direct_ms_per_token"] for row in cell_rows]
                ),
                "median_full_ms_per_token": median(
                    [row["full_ms_per_token"] for row in cell_rows]
                ),
                "direct_mode_rate": direct_rate,
                "subtracted_mode_rate": subtracted_rate,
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
                "selected_algorithm_shapes": sorted(
                    {
                        json.dumps(row["selected_algorithm_shape"], sort_keys=True)
                        for row in cell_rows
                    }
                ),
                "paired_algorithm_match": len(
                    {row["algorithm_blob"] for row in cell_rows}
                )
                == 1,
                "decode_algorithm_observation_count": sum(
                    row["decode_algorithm_observation_count"] for row in cell_rows
                ),
            }
    face_results = {}
    for face in FACES:
        pairs = []
        for rep in range(2):
            cell_rows = [cells[face][window]["rows"][rep] for window in WINDOWS]
            steps = [window - 1 for window in WINDOWS]
            direct_walls = [row["direct_decode_wall_ms"] for row in cell_rows]
            full_walls = [row["full_wall_ms"] for row in cell_rows]
            slope, intercept = ols(steps, direct_walls)
            full_slope, full_intercept = ols(steps, full_walls)
            subtracted_at_512 = cell_rows[-1]["subtracted_ms_per_token"]
            pairs.append(
                {
                    "rep": rep,
                    "steps": steps,
                    "direct_decode_walls_ms": direct_walls,
                    "full_walls_ms": full_walls,
                    "ols_slope_ms_per_token": slope,
                    "ols_intercept_ms": intercept,
                    "full_wall_ols_slope_ms_per_token": full_slope,
                    "full_wall_ols_intercept_ms": full_intercept,
                    "slope_128_256_ms_per_token": (direct_walls[1] - direct_walls[0])
                    / (steps[1] - steps[0]),
                    "slope_256_512_ms_per_token": (direct_walls[2] - direct_walls[1])
                    / (steps[2] - steps[1]),
                    "slope_128_512_ms_per_token": (direct_walls[2] - direct_walls[0])
                    / (steps[2] - steps[0]),
                    "subtracted_at_512_ms_per_token": subtracted_at_512,
                    "difference_subtracted_minus_slope_ms_per_token": subtracted_at_512
                    - slope,
                    "algorithm_blob_at_512": cell_rows[-1]["algorithm_blob"],
                    "paired_algorithm_match_at_512": len(
                        {row["algorithm_blob"] for row in cells[face][512]["rows"]}
                    )
                    == 1,
                }
            )
        differences = [
            pair["difference_subtracted_minus_slope_ms_per_token"] for pair in pairs
        ]
        slopes = [pair["ols_slope_ms_per_token"] for pair in pairs]
        subtracted = [pair["subtracted_at_512_ms_per_token"] for pair in pairs]
        effect = median(differences)
        bar = (
            3 * statistics.stdev(differences) / math.sqrt(len(differences))
            if len(differences) > 1
            else 0.0
        )
        if abs(effect) <= bar:
            direction = "A_SLOPE_WITHIN_BAR"
        elif effect > 0:
            direction = "B_SUBTRACTED_ABOVE_SLOPE_BEYOND_BAR"
        else:
            direction = "C_SLOPE_ABOVE_SUBTRACTED"
        if bar > abs(effect):
            verdict = "UNMEASURABLE_AT_THIS_COST"
        elif direction == "A_SLOPE_WITHIN_BAR":
            verdict = "RULER_STANDS"
        elif direction == "B_SUBTRACTED_ABOVE_SLOPE_BEYOND_BAR":
            verdict = "RULER_PESSIMISTIC_AT_BOARD_SCALE"
        else:
            verdict = "CORRECTION_DIRECTION_WRONG"
        face_results[face] = {
            "valid_processes": sum(row["valid"] for row in rows if row["face"] == face),
            "expected_processes": 6,
            "cells": cells[face],
            "replicate_pairs": pairs,
            "primary": {
                "median_ols_slope_ms_per_token": median(slopes),
                "median_subtracted_at_512_ms_per_token": median(subtracted),
                "difference_of_medians_ms_per_token": median(subtracted)
                - median(slopes),
                "difference_values_ms_per_token": differences,
                "median_paired_difference_ms_per_token": effect,
                "sample_sd_ms_per_token": (
                    statistics.stdev(differences) if len(differences) > 1 else 0.0
                ),
                "three_se_bar_ms_per_token": bar,
                "bar_formula": "3 * sample_SD(two replicate-paired differences) / sqrt(2)",
                "direction": direction,
                "verdict": verdict,
                "unmeasurable_override": bar > abs(effect),
                "algorithm_scope": "selected blob is prefill lm_head; no M=1 decode algorithm observation",
                "paired_algorithm_match_at_512": len(
                    {row["algorithm_blob"] for row in cells[face][512]["rows"]}
                )
                == 1,
            },
        }
    valid_count = sum(row["valid"] for row in rows)
    result = {
        "gate": "R454 Gate 8 bounded ruler test",
        "diagnostic_processes": len(rows),
        "valid_processes": valid_count,
        "complete": valid_count == len(rows),
        "cold_policy": "rep0 retained and excluded; rep1 steady; two processes per cell",
        "mode_rule": "descriptive only: direct per-token value > 1.10 * cell minimum is slow",
        "algorithm_audit": {
            "selected_shape_scope": "prefill lm_head",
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
            "paired_void_status": "PENDING_GATEKEEPER_DISPOSITION",
        },
        "faces": face_results,
        "operator_ruler_decision_required": any(
            item["primary"]["verdict"] == "RULER_PESSIMISTIC_AT_BOARD_SCALE"
            for item in face_results.values()
        ),
        "gatekeeper_reread_required": any(
            item["primary"]["verdict"] == "CORRECTION_DIRECTION_WRONG"
            for item in face_results.values()
        ),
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
            {
                "run_count": len(rows),
                "raw_originals": "<VAR_TMP>/r454-g8-output",
                "runs": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    session_path = Path(
        os.environ.get("R454_G8_SESSION_LOG", str(ROOT / "session.log"))
    )
    if session_path.exists():
        with session_path.open("a") as handle:
            for face in FACES:
                for window in WINDOWS:
                    cell = cells[face][window]
                    handle.write(
                        "R454_G8_MODE face=%s window=%s processes=2 slow=%d rate=%.6f algorithm_blobs=%s\n"  # noqa: UP031
                        % (
                            face,
                            window,
                            round(cell["direct_mode_rate"] * 2),
                            cell["direct_mode_rate"],
                            ",".join(cell["algorithm_blobs"]) or "NOT_LOGGED",
                        )
                    )
                primary = face_results[face]["primary"]
                handle.write(
                    "R454_G8_FACE face={} direction={} verdict={} difference_ms_per_token={:.9f} bar_ms_per_token={:.9f}\n".format(
                        face,
                        primary["direction"],
                        primary["verdict"],
                        primary["median_paired_difference_ms_per_token"],
                        primary["three_se_bar_ms_per_token"],
                    )
                )
    summary = {face: item["primary"] for face, item in face_results.items()}
    summary["valid_processes"] = valid_count
    summary["complete"] = result["complete"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
