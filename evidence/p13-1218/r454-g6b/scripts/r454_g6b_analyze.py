#!/usr/bin/env python3
"""Recompute Gate 6b arm summaries and algorithm-controlled pair statuses."""

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = {
    "phi4-mini": {
        "prefill_ms": 200.285506,
        "decode_ms_token": 10.911142,
        "crosscheck_decode_ms_token": 10.900569,
    },
    "gemma-4-e4b": {"prefill_ms": 335.583338, "decode_ms_token": 16.890879},
}
PAIRS = (("hybrid", "full-packed"), ("hybrid", "full-off"), ("full-packed", "full-off"))


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def pair_status(left, right, field):
    a = left.get(field)
    b = right.get(field)
    if not a or not b:
        return "VOID_MISSING_" + field.upper()
    if a != b:
        return "VOID_ALGORITHM_MISMATCH"
    return "PASS_ALGORITHM_MATCH"


def main():
    runs = {}
    run_rows = []
    for path in sorted(ROOT.glob("*/*/*/*.json")):
        data = json.loads(path.read_text())
        if "run_id" not in data:
            continue
        parts = path.relative_to(ROOT).parts
        face, arm, rep_dir = parts[:3]
        rep = int(rep_dir.replace("rep", ""))
        steady = data["steady"]
        decode_tokens = data["decode_tokens"]
        row = {
            "run_id": data["run_id"],
            "face": face,
            "arm": arm,
            "rep": rep,
            "result_path": path.relative_to(ROOT).as_posix(),
            "log_path": str(path.with_name("log").relative_to(ROOT)),
            "valid": data["valid"],
            "steady_n": steady["n"],
            "median_prefill_ms": steady["median_prefill_ms"],
            "median_decode_wall_ms": steady["median_decode_ms"],
            "decode_ms_per_token": steady["median_decode_ms"] / decode_tokens,
            "selected_algorithm_blob": data.get("selected_algorithm_blob"),
            "common_dense_algorithm_blob": data.get("common_dense_algorithm_blob"),
            "algorithm_blob_status": data.get("algorithm_blob_status"),
            "output_stream": data.get("output_gate", {}).get("stream_sha"),
            "output_logits": data.get("output_gate", {}).get("logits_sha256"),
            "result_md5": md5(path),
            "log_md5": md5(path.with_name("log")),
        }
        runs[(face, arm, rep)] = row
        run_rows.append(row)
    aggregates = {}
    for face in sorted({key[0] for key in runs}):
        for arm in ("hybrid", "full-packed", "full-off"):
            rows = [runs[(face, arm, rep)] for rep in (0, 1)]
            prefill = statistics.mean(row["median_prefill_ms"] for row in rows)
            decode_wall = statistics.mean(row["median_decode_wall_ms"] for row in rows)
            decode_tokens = 511
            aggregates[(face, arm)] = {
                "processes": 2,
                "steady_reps_excluded_cold": 2,
                "mean_steady_prefill_ms": prefill,
                "mean_steady_decode_wall_ms": decode_wall,
                "mean_steady_decode_ms_per_token": decode_wall / decode_tokens,
                "selected_algorithm_blobs": [
                    row["selected_algorithm_blob"] for row in rows
                ],
                "common_dense_algorithm_blobs": [
                    row["common_dense_algorithm_blob"] for row in rows
                ],
            }
    pair_rows = []
    for face in sorted({key[0] for key in runs}):
        for rep in (0, 1):
            for left_arm, right_arm in PAIRS:
                left = runs[(face, left_arm, rep)]
                right = runs[(face, right_arm, rep)]
                word_status = pair_status(left, right, "selected_algorithm_blob")
                common_status = pair_status(left, right, "common_dense_algorithm_blob")
                pair_rows.append(
                    {
                        "face": face,
                        "rep": rep,
                        "left": left_arm,
                        "right": right_arm,
                        "word_output_pair_status": word_status,
                        "common_dense_pair_status": common_status,
                        "word_output_paired_delta_quoted": word_status
                        == "PASS_ALGORITHM_MATCH",
                        "common_dense_paired_delta_quoted": common_status
                        == "PASS_ALGORITHM_MATCH",
                        "unpaired_diagnostic_prefill_delta_ms": left[
                            "median_prefill_ms"
                        ]
                        - right["median_prefill_ms"],
                        "unpaired_diagnostic_decode_ms_per_token_delta": left[
                            "decode_ms_per_token"
                        ]
                        - right["decode_ms_per_token"],
                    }
                )
    for face in sorted({key[0] for key in runs}):
        a = runs[(face, "full-packed", 0)]
        b = runs[(face, "full-packed", 1)]
        pair_rows.append(
            {
                "face": face,
                "rep": "cross_replicate",
                "left": "full-packed-rep0",
                "right": "full-packed-rep1",
                "word_output_pair_status": pair_status(a, b, "selected_algorithm_blob"),
                "common_dense_pair_status": pair_status(
                    a, b, "common_dense_algorithm_blob"
                ),
                "paired_delta_quoted": pair_status(a, b, "selected_algorithm_blob")
                == "PASS_ALGORITHM_MATCH",
            }
        )
    branches = {}
    predictions = {}
    for face, pred in PREDICTIONS.items():
        hybrid = aggregates[(face, "hybrid")]
        packed = aggregates[(face, "full-packed")]
        off = aggregates[(face, "full-off")]
        decode_gain = (
            off["mean_steady_decode_ms_per_token"]
            - hybrid["mean_steady_decode_ms_per_token"]
        )
        residual_off = hybrid["mean_steady_prefill_ms"] - off["mean_steady_prefill_ms"]
        residual_packed = (
            hybrid["mean_steady_prefill_ms"] - packed["mean_steady_prefill_ms"]
        )
        branches[face] = {
            "hybrid_decode_gain_vs_full_off_ms_per_token": decode_gain,
            "hybrid_prefill_minus_full_off_ms": residual_off,
            "hybrid_prefill_minus_full_packed_ms": residual_packed,
            "arm_pattern_branch": (
                "BRANCH_1_HYBRID_KEEPS_DECODE_GAIN_AND_CLEARS_PREFILL_TAX"
                if decode_gain > 0 and residual_off <= 0
                else "BRANCH_2_PREFILL_TAX_PERSISTS"
            ),
            "paired_verdict": "VOID_NO_VALID_WORD_OUTPUT_ALGORITHM_PAIR",
        }
        predictions[face] = {
            "prefill_prediction_ms": pred["prefill_ms"],
            "hybrid_mean_steady_prefill_ms": hybrid["mean_steady_prefill_ms"],
            "prefill_actual_minus_prediction_ms": hybrid["mean_steady_prefill_ms"]
            - pred["prefill_ms"],
            "decode_prediction_ms_per_token": pred["decode_ms_token"],
            "hybrid_mean_steady_decode_ms_per_token": hybrid[
                "mean_steady_decode_ms_per_token"
            ],
            "decode_actual_minus_prediction_ms_per_token": hybrid[
                "mean_steady_decode_ms_per_token"
            ]
            - pred["decode_ms_token"],
            "crosscheck_decode_ms_per_token": pred.get("crosscheck_decode_ms_token"),
            "score_basis": "ARM_LEVEL_COMPARISON_ONLY; NO_VALID_WORD_OUTPUT_PAIR",
        }
    result = {
        "run_count": len(run_rows),
        "valid_arm_files": sum(row["valid"] for row in run_rows),
        "cold_policy": "rep0 retained and excluded from each steady median; one steady rep per process; two processes per arm",
        "board_window": {"generation_tokens": 512, "decode_tokens": 511},
        "runs": run_rows,
        "aggregates": [
            {"face": face, "arm": arm, **values}
            for (face, arm), values in sorted(aggregates.items())
        ],
        "pair_checks": pair_rows,
        "valid_word_output_treatment_paired_comparisons": sum(
            row.get("word_output_paired_delta_quoted", False)
            for row in pair_rows
            if isinstance(row["rep"], int)
        ),
        "valid_common_dense_treatment_paired_comparisons": sum(
            row.get("common_dense_paired_delta_quoted", False)
            for row in pair_rows
            if isinstance(row["rep"], int)
        ),
        "valid_replicate_consistency_checks": sum(
            row.get("paired_delta_quoted", False)
            for row in pair_rows
            if row["rep"] == "cross_replicate"
        ),
        "prediction_comparisons": predictions,
        "pre_registered_branch_readout": branches,
        "algorithm_control": {
            "word_output_blob_observed": sum(
                bool(row["selected_algorithm_blob"]) for row in run_rows
            ),
            "word_output_blob_not_logged": sum(
                not bool(row["selected_algorithm_blob"]) for row in run_rows
            ),
            "rule": "A missing or different blob for the same dense shape is not a valid paired comparison.",
        },
        "board_edited": False,
        "answer_key_repinned": False,
        "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "RUN-DIGESTS.json").write_text(
        json.dumps(
            {
                "run_count": len(run_rows),
                "raw_originals": "<VAR_TMP>/r454-g6b-output",
                "runs": run_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "runs": len(run_rows),
                "valid_arm_files": result["valid_arm_files"],
                "valid_word_output_treatment_paired_comparisons": result[
                    "valid_word_output_treatment_paired_comparisons"
                ],
                "valid_common_dense_treatment_paired_comparisons": result[
                    "valid_common_dense_treatment_paired_comparisons"
                ],
                "branches": branches,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
