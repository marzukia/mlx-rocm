#!/usr/bin/env python3
"""Re-derive R211 attention cycle shares from the tracked phase bank."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

BAND = (0.85, 1.0)


def main():
    source = Path(sys.argv[1])
    out = Path(sys.argv[2])
    raw = source.read_bytes()
    data = json.loads(raw)
    result = {
        "source": str(source),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "method": {
            "denominator": "sum(phase_sums_cycles) for the same repetition",
            "multiplies_share": "(stage_cycles.score_multiply + stage_cycles.output_multiply) / denominator",
            "softmax_rescale_share": "stage_cycles.softmax_plus_rescale / denominator",
            "remaining_share": "1 - multiplies_share - softmax_rescale_share",
            "coverage_band": list(BAND),
            "coverage_clean_rule": "every included repetition has coverage_ratio in the inclusive band",
            "share_type": "cycle share, not wall share and not an anchor percentage",
        },
        "arms": {},
    }
    for arm in ("shipped", "candidate"):
        source_arm = data["arms"][arm]
        reconciliation = data["reconciliation"]["arms"][arm]
        rows = []
        for record in source_arm["per_rep"]:
            denominator = sum(record["phase_sums_cycles"])
            stages = record["stage_cycles"]
            multiplies = (stages["score_multiply"] + stages["output_multiply"]) / denominator
            softmax = stages["softmax_plus_rescale"] / denominator
            coverage = record["coverage_ratio"]
            rows.append({
                "rep": record["rep"], "coverage_ratio": coverage,
                "coverage_clean": BAND[0] <= coverage <= BAND[1],
                "multiplies_share": multiplies, "softmax_rescale_share": softmax,
                "remaining_share": 1.0 - multiplies - softmax,
            })
        clean = [row for row in rows if row["coverage_clean"]]
        outside = [row["rep"] for row in rows if not row["coverage_clean"]]
        summary = {}
        for key in ("multiplies_share", "softmax_rescale_share", "remaining_share"):
            values = [row[key] for row in clean]
            summary[key] = {
                "clean_count": len(values), "median": statistics.median(values),
                "min": min(values), "max": max(values),
            }
        result["arms"][arm] = {
            "recorded_coverage_gate": source_arm["coverage_gate"],
            "recorded_reconciliation_status": reconciliation["reconciliation_status"],
            "recorded_reconciliation_ratio": reconciliation["reconciliation_ratio"],
            "repetitions": rows, "clean_repetition_count": len(clean),
            "outside_band_repetitions": outside, "clean_share_summary": summary,
        }
    result["conclusion"] = {
        "shipped_coverage_clean_partition_exists": result["arms"]["shipped"]["clean_repetition_count"] == len(result["arms"]["shipped"]["repetitions"]),
        "candidate_coverage_clean_partition_exists": result["arms"]["candidate"]["clean_repetition_count"] == len(result["arms"]["candidate"]["repetitions"]),
        "fully_reconciled_partition_exists": any(
            arm["recorded_reconciliation_status"] == "PASS" and arm["clean_repetition_count"] == len(arm["repetitions"])
            for arm in result["arms"].values()
        ),
        "required_for_shipped_state": "A new shipped-state profiler capture must replace or repeat the out-of-band repetition and keep every repetition inside 85-100 percent coverage; stage reconciliation must also enter 0.90-1.10 before wall claims. No build or card is authorized by this zero-card order.",
    }
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["conclusion"], sort_keys=True))


if __name__ == "__main__":
    main()
