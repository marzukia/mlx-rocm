#!/usr/bin/env python3
"""Compute the R214 in-code counter reconciliation from raw arm evidence."""
import json
import re
import statistics
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    candidate = json.loads((root / "results/candidate.json").read_text())
    text = (root / "logs/candidate.log").read_text(errors="replace")
    final_lines = [line for line in text.splitlines() if "[r214-counter-final]" in line]
    if not final_lines:
        raise RuntimeError("missing r214-counter-final record")
    final = final_lines[-1]
    fields = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^ ]+)", final))
    all_walls = [r["wall_ms"] for r in candidate["reps"] if not r.get("error")]
    steady_walls = [r["wall_ms"] for r in candidate["reps"] if not r.get("cold") and not r.get("error")]
    estimated = float(fields["estimated_total_wall_ms"])
    sampled_wall = float(fields["sampled_wall_ms"])
    all_total = sum(all_walls)
    steady_total = sum(steady_walls)
    steady_median = statistics.median(steady_walls)
    decision = {
        "status": "INSTRUMENT_FINDING",
        "gate": "FAIL",
        "share_budget": False,
        "no_shares_published": True,
        "attention_class": "CLOSED_AS_MEASUREMENT_LIMIT",
        "library_counter_route": "NAMED",
        "formula": "final estimated_total_wall_ms / all-ten-repetition graded wall sum; sampled_wall_ms / all-ten-repetition graded wall sum is reported separately",
        "counter_final": fields,
        "sampled_call_count": int(fields["sampled_call_count"]),
        "sampled_windows": int(fields["sampled_windows"]),
        "amortised_cost_per_call_ms": float(fields["amortised_cost_per_call_ms"]),
        "estimated_total_wall_ms": estimated,
        "graded_all_rep_wall_ms": all_total,
        "graded_steady_wall_ms": steady_total,
        "graded_steady_median_ms": steady_median,
        "reconciliation_ratio": estimated / all_total,
        "sampled_wall_ratio": sampled_wall / all_total,
        "steady_sum_ratio": estimated / steady_total,
        "steady_median_ratio": estimated / steady_median,
        "reconciliation_band": [0.90, 1.10],
        "calibration_note": "the final calibration window includes process teardown; the sampled-wall ratio also falls outside the band, so the failure is not hidden by choosing the final estimate",
        "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED",
    }
    out.write_text(json.dumps(decision, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"gate": decision["gate"], "reconciliation_ratio": decision["reconciliation_ratio"],
                      "sampled_wall_ratio": decision["sampled_wall_ratio"],
                      "share_budget": decision["share_budget"]}, sort_keys=True))


if __name__ == "__main__":
    main()
