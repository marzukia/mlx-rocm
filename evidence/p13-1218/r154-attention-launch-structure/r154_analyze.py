#!/usr/bin/env python3
"""Reproduce the R154 read-only launch-structure analysis from banked traces."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("r154-analysis.json")
TIP = "e138ba52458830b8ce27b4ff06dd4ce88c76cdc3"


def load(rel):
    return json.loads((ROOT / rel).read_text())


def class_row(doc, arm, key):
    return next(
        row
        for row in doc["arms"][arm]["class_rollup"]
        if row.get("key") == key or row.get("class") == key
    )


def kernel_rows(doc, arm):
    rows = []
    for row in doc["arms"][arm]["kernel_rollup"]:
        key = row.get("key")
        name = key[0] if isinstance(key, list) else row.get("kernel_name", "")
        if "sdpa_flash_wmma" in name:
            kind = "wmma"
        elif "kernel_sdpav_1pass" in name:
            kind = "vector"
        elif "logsumexp_kernel" in name:
            kind = "logsumexp"
        else:
            continue
        rows.append(
            {
                "kind": kind,
                "launches": row["median_launches"],
                "ms": row["median_gpu_ms"],
                "kernel": name,
            }
        )
    return rows


def face(doc, arm, layers, reference_ms, reference_launches):
    total = class_row(doc, arm, "attention")
    rows = kernel_rows(doc, arm)
    by_kind = {
        kind: next(row for row in rows if row["kind"] == kind)
        for kind in ("wmma", "vector", "logsumexp")
    }
    wmma = by_kind["wmma"]
    vector = by_kind["vector"]
    lse = by_kind["logsumexp"]
    actual_launches = wmma["launches"] + vector["launches"]
    actual_ms = wmma["ms"] + vector["ms"]
    assert total["median_launches"] == actual_launches + lse["launches"]
    median_residual = total["median_gpu_ms"] - actual_ms - lse["ms"]
    reference_per_launch = reference_ms / reference_launches
    ours_per_launch = total["median_gpu_ms"] / total["median_launches"]
    return {
        "layers": layers,
        "source_arm": arm,
        "class_launches": total["median_launches"],
        "class_ms": total["median_gpu_ms"],
        "decomposition": by_kind,
        "actual_sdpa_launches": actual_launches,
        "actual_sdpa_ms": actual_ms,
        "median_aggregation_residual_ms": median_residual,
        "median_aggregation_note": "class rollup is the median of per-rep sums; kernel rows are sums of per-kernel medians",
        "class_ms_per_launch": ours_per_launch,
        "actual_sdpa_ms_per_launch": actual_ms / actual_launches,
        "reference_launches": reference_launches,
        "reference_ms": reference_ms,
        "reference_ms_per_launch": reference_per_launch,
        "class_to_reference_per_launch_ratio": ours_per_launch / reference_per_launch,
        "prediction_remove_one_vector_per_layer": {
            "class_launches": total["median_launches"] - layers,
            "actual_sdpa_launches": actual_launches - layers,
            "logsumexp_launches": lse["launches"],
            "required_attention_ms_reduction": vector["ms"],
            "reference_parity_not_implied": True,
            "required_token_stream_match": True,
            "required_logits_digest_match": True,
            "precision_move": False,
        },
    }


def phi4_trace_check():
    path = (
        ROOT
        / "evidence/p13-1218/r149-attention/traces/shipped/shipped_kernel_trace.csv"
    )
    with path.open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if "sdpa" in row["Kernel_Name"].lower()
            or "logsumexp" in row["Kernel_Name"].lower()
        ]
    assert len(rows) % 97 == 0
    counts = []
    for start in range(0, len(rows), 97):
        group = rows[start : start + 97]
        counts.append(
            {
                "wmma": sum("flash_wmma" in row["Kernel_Name"] for row in group),
                "vector": sum("sdpav_1pass" in row["Kernel_Name"] for row in group),
                "logsumexp": sum(
                    "logsumexp_kernel" in row["Kernel_Name"] for row in group
                ),
            }
        )
    assert all(row == {"wmma": 31, "vector": 64, "logsumexp": 2} for row in counts)
    return {
        "trace": "evidence/p13-1218/r149-attention/traces/shipped/shipped_kernel_trace.csv",
        "reps_checked": len(counts),
        "rows_per_rep": 97,
        "counts_per_rep": counts,
    }


def main():
    phi4 = load("evidence/p13-1218/r141/partition/analysis.json")
    llama32 = load("evidence/p13-1218/r140-partition/llama32/analysis.json")
    ref_phi4 = load("evidence/p13-1218/r146-reference/analysis.json")
    ref_llama32 = load("evidence/p13-1218/r152-reference/analysis.json")
    ref_phi4_ms = (
        sum(
            class_row(ref_phi4, arm, "attention")["kernel_ms_per_pass"]
            for arm in ("profiled-a", "profiled-b")
        )
        / 2
    )
    result = {
        "status": "READ_ONLY_ANALYSIS_BANKED_PENDING_CLOUDY_RULING",
        "source_tip": TIP,
        "card_minutes": 0,
        "build": False,
        "product_change": "NONE",
        "faces": {
            "phi4-mini": face(phi4, "control", 32, ref_phi4_ms, 64),
            "llama32-3b": face(
                llama32,
                "control",
                28,
                class_row(ref_llama32, "profiled-a", "attention")["kernel_ms_per_pass"],
                56,
            ),
        },
        "phi4_raw_trace_check": phi4_trace_check(),
        "prediction": {
            "restructure": "remove the second short-sequence vector SDPA launch per layer; retain the prefill WMMA and the first vector launch",
            "must_fall": "attention launch count and attention kernel-ms; the remaining per-launch cost must move toward the reference equivalent",
            "may_not_change": "bit-exact token stream and logits digest; no dtype or precision move",
            "matrix_gap_removal": "NONE_PREDICTED_BY_THIS_ATTENTION_ONLY_READ",
            "campaign": "BOTH_ATTENTION_AND_MATRIX_REQUIRED_ON_CURRENT_EVIDENCE",
        },
        "caveats": [
            "The class average includes two general logsumexp reductions; it is not a pure SDPA per-launch measurement.",
            "The llama32 source partition is INSTRUMENT_FINDING with coverage outside 0.85-1.0; its launch counts are trace observations, not a published wall partition.",
            "The phi4 source partition is CONTAMINATED_FOR_CLASS_PRICING; no new wall or speed claim is made.",
            "The logsumexp caller is not annotated by the banked trace; LogSumExp::eval_gpu proves the reduction, not its Python caller.",
        ],
    }
    r152_caveats = {
        "source": "evidence/p13-1218/r152-reference/",
        "prompt_n_match": False,
        "prompt_n": 1021,
        "expected_prompt_n": 1022,
        "regenerated_analysis": True,
        "bank_note": "evidence/p13-1218/r152-reference/bank-note.md",
    }
    result["r152_denominator_caveats"] = r152_caveats
    result["faces"]["llama32-3b"]["r152_denominator_caveats"] = r152_caveats
    result["caveats"].append(
        "Every llama32 reference figure taken from R152 carries prompt_n_match=false (1021 versus expected 1022) and regenerated_analysis=true."
    )
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUT),
                "phi4": result["faces"]["phi4-mini"][
                    "class_to_reference_per_launch_ratio"
                ],
                "llama32": result["faces"]["llama32-3b"][
                    "class_to_reference_per_launch_ratio"
                ],
                "trace_reps_checked": result["phi4_raw_trace_check"]["reps_checked"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
