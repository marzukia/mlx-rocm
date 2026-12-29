#!/usr/bin/env python3
"""ROUND 39C: join banked R33 reps to kernel-trace timestamps."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def family(name):
    if "qmm_wmma_dense_kernel" in name:
        return "qmm_wmma_dense_kernel"
    if "Cijk_" in name:
        return "Cijk_*"
    return "other"


def empty():
    return {"launches": 0, "gpu_ms": 0.0}


def add(bucket, name, row):
    bucket[name]["launches"] += 1
    bucket[name]["gpu_ms"] += (
        max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r39c_join.py ANALYSIS_JSON CSV_PATH OUT_DIR")
    analysis_path, csv_path, out_dir = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    analysis = json.loads(analysis_path.read_text())
    records = []
    for arm in analysis.get("arms", []):
        for rec in arm.get("records", []):
            records.append((arm, rec))
    joined = [[] for _ in records]
    with csv_path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            start = int(row["Start_Timestamp"])
            for index, (_arm, rec) in enumerate(records):
                if rec.get("start_ns", 0) <= start <= rec.get("end_ns", 0):
                    joined[index].append(row)
                    break
    arm_results = []
    rep_results = []
    for arm, rec in records:
        buckets = defaultdict(empty)
        for row in joined[records.index((arm, rec))]:
            add(buckets, family(row.get("Kernel_Name") or "(unnamed)"), row)
        qmm = buckets["qmm_wmma_dense_kernel"]
        cijk = buckets["Cijk_*"]
        other = buckets["other"]
        result = {
            "arm": arm.get("name"),
            "N": arm.get("N"),
            "round": rec.get("round"),
            "rep": rec.get("rep"),
            "selected_rows": len(joined[records.index((arm, rec))]),
            "qmm_launches": qmm["launches"],
            "qmm_gpu_ms": qmm["gpu_ms"],
            "cijk_launches": cijk["launches"],
            "cijk_gpu_ms": cijk["gpu_ms"],
            "other_launches": other["launches"],
            "other_gpu_ms": other["gpu_ms"],
            "wall_ms": rec.get("wall_ms"),
            "hits": rec.get("hits"),
            "inserts": rec.get("inserts"),
        }
        rep_results.append(result)
    for arm in analysis.get("arms", []):
        rows = [r for r in rep_results if r["arm"] == arm.get("name")]
        summary = {"arm": arm.get("name"), "N": arm.get("N"), "reps": len(rows)}
        for key in (
            "selected_rows",
            "qmm_launches",
            "qmm_gpu_ms",
            "cijk_launches",
            "cijk_gpu_ms",
            "other_launches",
            "other_gpu_ms",
            "wall_ms",
        ):
            summary[key] = sum(r[key] for r in rows)
        if summary["qmm_launches"] and summary["cijk_launches"]:
            summary["attribution"] = "BOTH_FAMILIES"
        elif summary["qmm_launches"]:
            summary["attribution"] = "QMM_FAMILY_ONLY"
        elif summary["cijk_launches"]:
            summary["attribution"] = "CIJK_FAMILY_ONLY"
        else:
            summary["attribution"] = "NO_MATRIX_FAMILY"
        summary["warm"] = any(rec.get("hits", 0) > 0 for rec in arm.get("records", []))
        arm_results.append(summary)
    expected = analysis.get("profiler", {}).get("selected_kernel_rows")
    selected = sum(r["selected_rows"] for r in rep_results)
    warm_both = any(
        r["warm"] and r["attribution"] == "BOTH_FAMILIES" for r in arm_results
    )
    if warm_both:
        attribution = "KERNEL_STORY_REOPENED"
    elif all(
        r["attribution"] == "QMM_FAMILY_ONLY" for r in arm_results if not r["warm"]
    ) and all(r["attribution"] == "CIJK_FAMILY_ONLY" for r in arm_results if r["warm"]):
        attribution = "MEASURED_KERNEL_PARTITION"
    else:
        attribution = "BOUNDED_INFERENCE"
    result = {
        "status": "PASS" if expected == selected else "JOIN_COVERAGE_FAIL",
        "expected_selected_rows": expected,
        "selected_rows": selected,
        "attribution": attribution,
        "warm_both_families": warm_both,
        "arms": arm_results,
        "reps": rep_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r39c-join.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# R39C timestamp/kernel join",
        "",
        "Source: r33a2 per-rep start_ns/end_ns joined to banked kernel_trace.csv by Start_Timestamp. No new profiled arm was run. R38 a3 traces are absent.",
        "JOIN: status={} expected_selected_rows={} selected_rows={} attribution={} warm_both_families={}.".format(
            result["status"], expected, selected, attribution, warm_both
        ),
    ]
    for row in arm_results:
        lines.append(
            "ARM N={} reps={} selected_rows={} qmm_launches={} qmm_gpu_ms={} cijk_launches={} cijk_gpu_ms={} other_launches={} other_gpu_ms={} wall_ms={} attribution={} warm={}.".format(
                row["N"],
                row["reps"],
                row["selected_rows"],
                row["qmm_launches"],
                row["qmm_gpu_ms"],
                row["cijk_launches"],
                row["cijk_gpu_ms"],
                row["other_launches"],
                row["other_gpu_ms"],
                row["wall_ms"],
                row["attribution"],
                row["warm"],
            )
        )
    for row in rep_results:
        lines.append(
            "REP arm={} round={} rep={} qmm_launches={} qmm_gpu_ms={} cijk_launches={} cijk_gpu_ms={} other_launches={} other_gpu_ms={}.".format(
                row["arm"],
                row["round"],
                row["rep"],
                row["qmm_launches"],
                row["qmm_gpu_ms"],
                row["cijk_launches"],
                row["cijk_gpu_ms"],
                row["other_launches"],
                row["other_gpu_ms"],
            )
        )
    lines.append(
        "No percentages, PR, anchor change, engine change, or new profiled run."
    )
    (out_dir / "r39c-join.md").write_text("\n".join(lines) + "\n")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
