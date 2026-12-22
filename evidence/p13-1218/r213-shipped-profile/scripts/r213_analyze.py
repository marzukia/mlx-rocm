#!/usr/bin/env python3
"""Analyze one R213 shipped profiler arm with the banked R150 formulas."""
import importlib.util
import json
import statistics
import sys
from pathlib import Path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(sys.argv[1]).resolve()
    analyzer = load(sys.argv[2], "r150_analyzer")
    expected = sys.argv[3]
    name = "shipped-retry"
    arm = analyzer.analyze_arm(root, name, expected)
    payload = json.loads((root / "results" / f"{name}.json").read_text())
    trace = next((root / "traces" / name).rglob("*_kernel_trace.csv"))
    rows = [row for row in analyzer.trace_rows(trace) if "kernel_sdpa_flash_wmma" in (row.get("Kernel_Name") or "")]
    segments = analyzer.log_segments(root / "logs" / f"{name}.log")
    rates = []
    for record in payload["reps"]:
        if record.get("cold"):
            continue
        rep = record["rep"]
        selected = sorted(
            [row for row in rows if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]],
            key=lambda row: int(row["Start_Timestamp"]),
        )
        vectors, _, _ = analyzer.phase_vectors(segments[rep])
        thread_values = {int(row["Workgroup_Size_X"]) for row in selected}
        if len(thread_values) != 1:
            continue
        groups, _ = analyzer.phase_groups(vectors, thread_values.pop())
        if len(groups) != len(selected):
            continue
        for group, row in zip(groups, selected):
            duration_ms = max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            if duration_ms > 0:
                rates.append(sum(group) / duration_ms)
    if not rates:
        raise RuntimeError("no calibration rates")
    cycles_per_ms = statistics.median(rates)
    class_ms = next(row["kernel_ms_per_pass"] for row in arm["class_rollup"] if row["class"] == "attention")
    stage_cycles = sum(row["cycles_per_pass"] for row in arm["stage_rollup"])
    all_cycles = arm["attention_cycles_per_pass"]
    stage_ms = stage_cycles / cycles_per_ms
    all_ms = all_cycles / cycles_per_ms
    ratio = stage_ms / class_ms
    all_ratio = all_ms / class_ms
    reconciliation = {
        "arm": name, "calibration_cycles_per_ms": cycles_per_ms,
        "calibration_samples": len(rates), "counted_stage_cycles_per_pass": stage_cycles,
        "counted_stage_ms_per_pass": stage_ms, "class_attention_ms_per_pass": class_ms,
        "reconciliation_ratio": ratio, "reconciliation_band": [0.90, 1.10],
        "reconciliation_status": "PASS" if 0.90 <= ratio <= 1.10 else "FAIL",
        "all_phase_cycles_per_pass": all_cycles, "all_phase_ms_per_pass": all_ms,
        "all_phase_reconciliation_ratio": all_ratio,
        "coverage_ratio": arm["coverage_ratio"],
        "per_rep_coverage_min": min(arm["per_rep_coverage"]), "errors": arm["errors"],
    }
    rows_exist = len(rows) > 0 and bool(arm["kernel_rollup"])
    coverage_pass = arm["coverage_gate"]["status"] == "PASS"
    reconciliation_pass = reconciliation["reconciliation_status"] == "PASS"
    no_errors = not arm["errors"]
    both_pass = bool(rows_exist and coverage_pass and reconciliation_pass and no_errors)
    analysis = {
        "status": "COMPLETE" if both_pass else "GATE_FAIL",
        "arms": {"shipped": arm}, "reconciliation": {"arms": {name: reconciliation}},
        "gates": {
            "kernel_rows_exist": rows_exist, "kernel_row_count": len(rows),
            "coverage_pass": coverage_pass, "reconciliation_pass": reconciliation_pass,
            "no_analyzer_errors": no_errors, "both_gates_pass": both_pass,
            "coverage_band": [0.85, 1.0], "reconciliation_band": [0.90, 1.10],
        },
        "share_budget": both_pass, "wall_claim": False,
        "profiling_inflation_caveat": "approximately 5.5 percent; shares only, no wall claim",
        "wheel_md5": expected, "source_head": payload["repo_head"],
        "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED",
    }
    (root / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + "\n")
    decision = {
        "status": analysis["status"], "kernel_rows": len(rows),
        "coverage_gate": arm["coverage_gate"], "coverage_ratio": arm["coverage_ratio"],
        "per_rep_coverage": arm["per_rep_coverage"],
        "reconciliation": reconciliation, "both_gates_pass": both_pass,
        "share_budget": both_pass, "wall_claim": False,
        "multiplies_share": arm["multiplies_share"],
        "softmax_rescale_share": arm["softmax_rescale_share"],
        "stage_rollup": arm["stage_rollup"], "errors": arm["errors"],
        "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED",
    }
    (root / "gate-decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": analysis["status"], "kernel_rows": len(rows),
                      "coverage": arm["coverage_gate"]["status"],
                      "reconciliation": reconciliation["reconciliation_status"],
                      "both_gates_pass": both_pass, "share_budget": both_pass}, sort_keys=True))


if __name__ == "__main__":
    main()
