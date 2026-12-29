#!/usr/bin/env python3
"""Recompute Gate 6c-R with the untreated-arm three-SE ruler."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def three_se(values):
    return 3 * sd(values) / math.sqrt(len(values)) if values else None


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
    values = {
        arm: [by_key[(arm, rep)]["steady_prefill_ms"] for rep in range(5)]
        for arm in ("hybrid", "full-off")
    }
    control = values["full-off"]
    hybrid = values["hybrid"]
    control_sd = sd(control)
    control_three_se = three_se(control)
    hybrid_three_se = three_se(hybrid)
    paired = [
        {
            "rep": rep,
            "hybrid_prefill_ms": hybrid[rep],
            "full_off_prefill_ms": control[rep],
            "delta_ms": hybrid[rep] - control[rep],
        }
        for rep in range(5)
    ]
    median_paired_delta = statistics.median(item["delta_ms"] for item in paired)
    median_arm_delta = statistics.median(hybrid) - statistics.median(control)
    mean_delta = statistics.mean(hybrid) - statistics.mean(control)
    relation = (
        "BELOW_BAR" if abs(median_paired_delta) < control_three_se else "ABOVE_BAR"
    )
    bar_over_15 = control_three_se > 15.0
    if bar_over_15:
        verdict = "UNMEASURABLE_AT_THIS_COST"
    elif relation == "BELOW_BAR":
        verdict = "CLEAN_BELOW_CONTROL_THREE_SE"
    else:
        verdict = "REAL_EFFECT_ABOVE_CONTROL_THREE_SE"
    result = {
        "run_count": len(rows),
        "valid_arm_files": sum(row["valid"] for row in rows),
        "cold_policy": "rep0 retained and excluded; five steady processes per arm; alternating order",
        "target_leg": "prefill",
        "generation_tokens_for_output_gate": 8,
        "runs": rows,
        "control_arm_spread": {
            "n": 5,
            "values_ms": control,
            "range_ms": max(control) - min(control),
            "range_percent_of_mean": 100
            * (max(control) - min(control))
            / statistics.mean(control),
            "sample_sd_ms": control_sd,
            "three_se_ms": control_three_se,
        },
        "hybrid_spread": {
            "n": 5,
            "values_ms": hybrid,
            "range_ms": max(hybrid) - min(hybrid),
            "sample_sd_ms": sd(hybrid),
            "three_se_ms": hybrid_three_se,
        },
        "paired_diagnostics": paired,
        "median_paired_delta_ms": median_paired_delta,
        "median_of_arm_medians_delta_ms": median_arm_delta,
        "mean_delta_ms": mean_delta,
        "quadrature_delta_bar_ms": math.sqrt(control_three_se**2 + hybrid_three_se**2),
        "verdict_rule": "Compute full-off sample three-SE at n=5; clean if abs(median paired delta) is below it, real if above it; if that bar exceeds 15 ms, publish UNMEASURABLE_AT_THIS_COST.",
        "effect_relation": relation,
        "control_bar_exceeds_15ms": bar_over_15,
        "pre_registered_verdict": verdict,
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
                "raw_originals": "<VAR_TMP>/r454-g6cr-output",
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
                "control_three_se_ms": control_three_se,
                "median_paired_delta_ms": median_paired_delta,
                "effect_relation": relation,
                "bar_over_15ms": bar_over_15,
                "verdict": verdict,
                "control_spread": result["control_arm_spread"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
