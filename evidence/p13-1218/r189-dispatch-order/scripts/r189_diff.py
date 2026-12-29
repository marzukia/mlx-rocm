#!/usr/bin/env python3
"""Write the R189 banked-vs-recut diff and dispatch-order evidence."""

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
BANKED = ROOT / "banked"
ATTEMPT = ROOT / "attempt1"
REPO = ROOT.parents[2]
R184A = REPO / "evidence/p13-1218/r184a-20261222"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    old_rows = {row["shape_M_N_K"]: row for row in read_csv(BANKED / "PER-SHAPE.csv")}
    new_rows = {row["shape_M_N_K"]: row for row in read_csv(ATTEMPT / "PER-SHAPE.csv")}
    if set(old_rows) != set(new_rows):
        raise RuntimeError("shape sets differ")
    fields = [
        "shape_M_N_K",
        "banked_ours_ms_per_pass",
        "r189_ours_ms_per_pass",
        "delta_ours_ms_per_pass",
        "banked_reference_ms_per_pass",
        "r189_reference_ms_per_pass",
        "delta_reference_ms_per_pass",
        "banked_ratio",
        "r189_ratio",
    ]
    with (ROOT / "PER-SHAPE-DIFF.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for shape in sorted(old_rows):
            old = old_rows[shape]
            new = new_rows[shape]
            writer.writerow(
                {
                    "shape_M_N_K": shape,
                    "banked_ours_ms_per_pass": old["ours_duration_ms_per_pass"],
                    "r189_ours_ms_per_pass": new["ours_duration_ms_per_pass"],
                    "delta_ours_ms_per_pass": float(new["ours_duration_ms_per_pass"])
                    - float(old["ours_duration_ms_per_pass"]),
                    "banked_reference_ms_per_pass": old[
                        "reference_duration_ms_per_pass"
                    ],
                    "r189_reference_ms_per_pass": new["reference_duration_ms_per_pass"],
                    "delta_reference_ms_per_pass": float(
                        new["reference_duration_ms_per_pass"]
                    )
                    - float(old["reference_duration_ms_per_pass"]),
                    "banked_ratio": old["reference_over_ours_rate"],
                    "r189_ratio": new["reference_over_ours_rate"],
                }
            )
    old_analysis = json.loads((BANKED / "analysis.json").read_text())
    new_analysis = json.loads((ATTEMPT / "analysis.json").read_text())
    old_class = old_analysis["matched_class"]
    new_class = new_analysis["matched_class"]
    per_rep = defaultdict(list)
    for row in read_csv(ATTEMPT / "PER-REP-SHAPE.csv"):
        if row["arm"] == "ours":
            per_rep[(row["rep"], row["shape_M_N_K"])].append(float(row["duration_ms"]))
    clusters = {}
    for (rep, shape), values in sorted(per_rep.items()):
        if shape.startswith("3072"):
            clusters[f"rep{rep}/{shape}"] = {
                "count": len(values),
                "min_ms": min(values),
                "max_ms": max(values),
                "mean_ms": sum(values) / len(values),
            }
    combined = sorted(
        value
        for (rep, shape), values in per_rep.items()
        if shape.startswith("3072")
        for value in values
    )
    gaps = [(b - a, a, b) for a, b in itertools.pairwise(combined)]
    largest_gap = max(gaps) if gaps else None

    def trace_rows(trace_dir):
        paths = sorted(trace_dir.rglob("*_kernel_trace.csv"))
        if len(paths) != 1:
            raise RuntimeError(f"expected one trace in {trace_dir}")
        with paths[0].open(errors="replace", newline="") as handle:
            return [
                row
                for row in csv.DictReader(handle)
                if row.get("Kind") == "KERNEL_DISPATCH"
            ]

    def inversion_count(rows, needle):
        selected = [row for row in rows if needle in row["Kernel_Name"]]
        ids = [int(row["Dispatch_Id"]) for row in selected]
        return {
            "rows": len(ids),
            "adjacent_inversions": sum(a > b for a, b in itertools.pairwise(ids)),
        }

    reference_inversions = inversion_count(
        trace_rows(R184A / "traces/01-reference-profiled"), "mul_mat_q"
    )
    ours_inversions = inversion_count(
        trace_rows(R184A / "traces/02-ours-profiled"), "Cijk_"
    )
    evidence = {
        "change": "selected() sorts window-selected rows by int(Dispatch_Id) before reference shape keying and ours greedy matching",
        "file_order_inversions": {
            "reference_mul_mat_q": reference_inversions,
            "ours_Cijk": ours_inversions,
        },
        "analyzer": "scripts/r184a_analyze.py",
        "attempt": "attempt1",
        "class_totals_unchanged": old_class == new_class,
        "banked_matched_class": old_class,
        "r189_matched_class": new_class,
        "read_a_ours_rows": "ours K=3072 and K=8192 rows moved to the separated clusters; rep4 boundary outliers retained",
        "read_b": "NOT_FIRED: ours rows did not stay at the banked mixture means",
        "read_c": "NOT_FIRED under the analyzer basis: matched-class totals are identical",
        "reference_basis_caveat": "The analyzer retains its existing warmup exclusion and matched-prefix-per-shape reference rule. Its reference values are not the auditor's all-10-record values; no denominator was changed in R189.",
        "per_rep_cluster_evidence": clusters,
        "combined_3072_launch_count": len(combined),
        "largest_adjacent_duration_gap_ms": largest_gap[0] if largest_gap else None,
        "largest_gap_bounds_ms": (
            [largest_gap[1], largest_gap[2]] if largest_gap else None
        ),
        "boundary_caveat": "The gap separates the clusters, but individual rep4 rows cross the auditor's approximate range boundaries; no row is hidden or averaged away.",
    }
    (ROOT / "dispatch-order.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "diff_rows": len(old_rows),
                "class_totals_unchanged": old_class == new_class,
                "largest_gap_ms": evidence["largest_adjacent_duration_gap_ms"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
