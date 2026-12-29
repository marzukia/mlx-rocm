#!/usr/bin/env python3
"""Recompute Gate 6c prefill comparisons and recipe provenance."""

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    rows = []
    for path in sorted(ROOT.glob("gemma-4-e4b/*/*/*.json")):
        data = json.loads(path.read_text())
        if "run_id" not in data:
            continue
        parts = path.relative_to(ROOT).parts
        arm, rep_dir = parts[1], parts[2]
        rep = int(rep_dir.replace("rep", ""))
        steady = data["steady"]
        rows.append(
            {
                "run_id": data["run_id"],
                "arm": arm,
                "rep": rep,
                "valid": data["valid"],
                "result_path": path.relative_to(ROOT).as_posix(),
                "log_path": str(path.with_name("log").relative_to(ROOT)),
                "steady_prefill_ms": steady["median_prefill_ms"],
                "steady_decode_wall_ms": steady["median_decode_ms"],
                "all_reps": [
                    {
                        "rep": r["rep"],
                        "cold": r["cold"],
                        "prefill_wall_ms": r.get("prefill_wall_ms"),
                        "decode_wall_ms": r.get("decode_wall_ms"),
                    }
                    for r in data["reps"]
                ],
                "selected_algorithm_blob": data.get("selected_algorithm_blob"),
                "algorithm_blob_status": data.get("algorithm_blob_status"),
                "batched_recipe": data.get("batched_recipe"),
                "rocblas_f32_solution_index": data.get("rocblas_f32_solution_index"),
                "rocblas_f32_batched_solution_index": data.get(
                    "rocblas_f32_batched_solution_index"
                ),
                "output_stream": data.get("output_gate", {}).get("stream_sha"),
                "output_logits": data.get("output_gate", {}).get("logits_sha256"),
                "result_md5": md5(path),
                "log_md5": md5(path.with_name("log")),
            }
        )
    by_key = {(row["arm"], row["rep"]): row for row in rows}
    comparisons = {}
    for basis in ("steady", "all_reps"):
        means = {}
        for arm in ("hybrid", "full-off"):
            if basis == "steady":
                values = [by_key[(arm, rep)]["steady_prefill_ms"] for rep in (0, 1)]
            else:
                values = [
                    r["prefill_wall_ms"]
                    for rep in (0, 1)
                    for r in by_key[(arm, rep)]["all_reps"]
                ]
            means[arm] = statistics.mean(values)
        delta = means["hybrid"] - means["full-off"]
        pct = 100 * delta / means["full-off"]
        comparisons[basis] = {
            "hybrid_mean_prefill_ms": means["hybrid"],
            "full_off_mean_prefill_ms": means["full-off"],
            "hybrid_minus_full_off_ms": delta,
            "percent_difference": pct,
            "within_2_percent": abs(pct) <= 2,
        }
    paired = []
    for rep in (0, 1):
        hybrid = by_key[("hybrid", rep)]["steady_prefill_ms"]
        off = by_key[("full-off", rep)]["steady_prefill_ms"]
        paired.append(
            {
                "rep": rep,
                "hybrid_prefill_ms": hybrid,
                "full_off_prefill_ms": off,
                "delta_ms": hybrid - off,
                "percent_difference": 100 * (hybrid - off) / off,
            }
        )
    result = {
        "run_count": len(rows),
        "valid_arm_files": sum(row["valid"] for row in rows),
        "cold_policy": "rep0 retained and excluded from steady estimates; cold-inclusive means are separately labelled diagnostics",
        "target_leg": "prefill",
        "generation_tokens_for_output_gate": 8,
        "runs": rows,
        "comparisons": comparisons,
        "steady_paired_diagnostics": paired,
        "pre_registered_verdict": (
            "WITHIN_2_PERCENT_HYBRID_CLEAN_ON_BOTH_FAMILIES"
            if comparisons["steady"]["within_2_percent"]
            else "DISAGREEMENT_RE_READ_BEFORE_PREP"
        ),
        "recipe_control": {
            "forced_recipe": "rocblas_f32_solution_index_0",
            "all_runs_match": len({row["batched_recipe"] for row in rows}) == 1,
            "hipblaslt_blob_status_counts": {
                status: sum(row["algorithm_blob_status"] == status for row in rows)
                for status in {row["algorithm_blob_status"] for row in rows}
            },
        },
        "output_gate": {
            "token_streams_match_pin": all(
                row["output_stream"] == "983936ba9bae06ec" for row in rows
            ),
            "full_off_logits_match_pin": all(
                row["output_logits"]
                == "60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe"
                for row in rows
                if row["arm"] == "full-off"
            ),
            "hybrid_logits_match_pin": all(
                row["output_logits"]
                == "60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe"
                for row in rows
                if row["arm"] == "hybrid"
            ),
        },
        "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
        "board_edited": False,
        "answer_key_repinned": False,
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (ROOT / "RUN-DIGESTS.json").write_text(
        json.dumps(
            {
                "run_count": len(rows),
                "raw_originals": "<VAR_TMP>/r454-g6c-output",
                "runs": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "runs": len(rows),
                "comparisons": comparisons,
                "verdict": result["pre_registered_verdict"],
                "paired": paired,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
