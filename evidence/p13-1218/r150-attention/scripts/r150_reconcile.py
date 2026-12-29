#!/usr/bin/env python3
import importlib.util
import json
import statistics
import sys
from pathlib import Path


def load_analyzer(path):
    spec = importlib.util.spec_from_file_location("r150_analyzer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r150_reconcile.py R150_ROOT ANALYZER_PY")
    root = Path(sys.argv[1]).resolve()
    analyzer = load_analyzer(sys.argv[2])
    result = json.loads((root / "analysis.json").read_text())
    output = {"arms": {}, "control_attention_ms": 35.17849200000001}
    for name in ("shipped", "candidate"):
        arm = result["arms"][name]
        payload = json.loads((root / "results" / f"{name}.json").read_text())
        trace = next((root / "traces" / name).rglob("*_kernel_trace.csv"))
        rows = [
            row
            for row in analyzer.trace_rows(trace)
            if "kernel_sdpa_flash_wmma" in (row.get("Kernel_Name") or "")
        ]
        segments = analyzer.log_segments(root / "logs" / f"{name}.log")
        rates = []
        for record in payload["reps"]:
            if record.get("cold"):
                continue
            rep = record["rep"]
            selected = sorted(
                [
                    row
                    for row in rows
                    if record["start_ns"]
                    <= int(row["Start_Timestamp"])
                    <= record["end_ns"]
                ],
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
                duration_ms = (
                    max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"]))
                    / 1e6
                )
                if duration_ms > 0:
                    rates.append(sum(group) / duration_ms)
        if not rates:
            raise RuntimeError(f"no calibration rates for {name}")
        cycles_per_ms = statistics.median(rates)
        class_ms = next(
            row["kernel_ms_per_pass"]
            for row in arm["class_rollup"]
            if row["class"] == "attention"
        )
        stage_cycles = sum(row["cycles_per_pass"] for row in arm["stage_rollup"])
        all_cycles = arm["attention_cycles_per_pass"]
        stage_ms = stage_cycles / cycles_per_ms
        all_ms = all_cycles / cycles_per_ms
        ratio = stage_ms / class_ms
        all_ratio = all_ms / class_ms
        row = {
            "arm": name,
            "calibration_cycles_per_ms": cycles_per_ms,
            "calibration_samples": len(rates),
            "counted_stage_cycles_per_pass": stage_cycles,
            "counted_stage_ms_per_pass": stage_ms,
            "class_attention_ms_per_pass": class_ms,
            "reconciliation_ratio": ratio,
            "reconciliation_band": [0.90, 1.10],
            "reconciliation_status": "PASS" if 0.90 <= ratio <= 1.10 else "FAIL",
            "all_phase_cycles_per_pass": all_cycles,
            "all_phase_ms_per_pass": all_ms,
            "all_phase_reconciliation_ratio": all_ratio,
            "probe_overhead_vs_r141_ms": class_ms - output["control_attention_ms"],
            "coverage_ratio": arm["coverage_ratio"],
            "per_rep_coverage_min": min(arm["per_rep_coverage"]),
            "errors": arm["errors"],
        }
        output["arms"][name] = row
    (root / "reconciliation.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    for row in output["arms"].values():
        print(
            "RECONCILIATION arm={arm} counted_stage_cycles={counted_stage_cycles_per_pass} "
            "calibration_cycles_per_ms={calibration_cycles_per_ms} counted_stage_ms={counted_stage_ms_per_pass} "
            "class_attention_ms={class_attention_ms_per_pass} ratio={reconciliation_ratio} "
            "band=0.90-1.10 status={reconciliation_status} all_phase_ms={all_phase_ms_per_pass} "
            "all_phase_ratio={all_phase_reconciliation_ratio} probe_overhead_vs_r141_ms={probe_overhead_vs_r141_ms} "
            "coverage_ratio={coverage_ratio} per_rep_coverage_min={per_rep_coverage_min}".format(
                **row
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
