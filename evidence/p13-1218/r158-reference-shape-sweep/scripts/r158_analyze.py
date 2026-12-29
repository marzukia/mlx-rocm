#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

LENGTHS = (489, 978, 1467)
CLASSES = ("matrix", "attention", "other")
LAYERS = 32
HEADS = 24
HEAD_DIM = 128
WORK_LAUNCHES = 31


def class_for(name):
    n = name.lower()
    if any(x in n for x in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        x in n
        for x in (
            "cijk",
            "qmm",
            "qmv",
            "gemm",
            "matmul",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    ):
        return "matrix"
    return "other"


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_env(path):
    result = {}
    if not path.exists():
        return result
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
    return result


def trace_paths(run_dir):
    return sorted((run_dir / "traces").rglob("*_kernel_trace.csv"))


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def grid_shape(row):
    return " ".join(row.get("Grid_Size_" + axis, "") for axis in "XYZ")


def analyze_run(root, length):
    run_dir = root / "runs" / str(length)
    raw_path = run_dir / "raw" / "reference.json"
    errors = []
    result = {
        "length": length,
        "status": "INSTRUMENT_FINDING",
        "partition_published": False,
        "errors": errors,
        "coverage_ratio": None,
        "coverage_gate": {"status": "FAIL", "band": [0.85, 1.0]},
        "class_rollup": [],
        "kernel_rollup": [],
        "per_rep": [],
    }
    if not raw_path.exists():
        errors.append("RAW_RESULT_MISSING")
        return result
    payload = json.loads(raw_path.read_text())
    records = [
        row
        for row in payload.get("records", [])
        if not row.get("warmup") and row.get("prompt_n") == length
    ]
    if len(records) != 9:
        errors.append(f"STEADY_RECORD_COUNT={len(records)}")
    paths = trace_paths(run_dir)
    if len(paths) != 1:
        errors.append(f"TRACE_CSV_COUNT={len(paths)}")
        return result
    rows = trace_rows(paths[0])
    per_rep = []
    kernel_series = defaultdict(list)
    for record in records:
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        classes = {name: [0, 0.0] for name in CLASSES}
        kernels = {}
        for row in selected:
            name = row.get("Kernel_Name") or "(unnamed)"
            duration = (
                max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            )
            cls = class_for(name)
            classes[cls][0] += 1
            classes[cls][1] += duration
            key = (name, grid_shape(row))
            if key not in kernels:
                kernels[key] = [0, 0.0]
            kernels[key][0] += 1
            kernels[key][1] += duration
        wall = float(record["http_wall_ms"])
        total = sum(value[1] for value in classes.values())
        coverage = total / wall if wall else None
        per_rep.append(
            {
                "index": record.get("index"),
                "wall_ms": wall,
                "prompt_ms": float(record["prompt_ms"]),
                "classes": classes,
                "kernel_rows": [
                    {
                        "kernel_name": key[0],
                        "grid_shape": key[1],
                        "launches": value[0],
                        "gpu_ms": value[1],
                    }
                    for key, value in sorted(kernels.items())
                ],
                "gpu_total_ms": total,
                "coverage_ratio": coverage,
            }
        )
        for key, value in kernels.items():
            kernel_series[key].append(value)
    if not per_rep:
        errors.append("NO_SELECTED_RECORDS")
    profile_total = sum(row["wall_ms"] for row in per_rep)
    gpu_total = sum(row["gpu_total_ms"] for row in per_rep)
    coverage = gpu_total / profile_total if profile_total else None
    per_rep_coverage = [
        row["coverage_ratio"] for row in per_rep if row["coverage_ratio"] is not None
    ]
    if coverage is None or not 0.85 <= coverage <= 1.0:
        errors.append("COVERAGE_OUT_OF_BAND")
    if (
        any(value is None or not 0.85 <= value <= 1.0 for value in per_rep_coverage)
        or len(per_rep_coverage) != 9
    ):
        errors.append("PER_REP_COVERAGE_OUT_OF_BAND")
    class_rollup = []
    for cls in CLASSES + ("total",):
        if cls == "total":
            values = [
                [
                    sum(value[0] for value in row["classes"].values()),
                    row["gpu_total_ms"],
                ]
                for row in per_rep
            ]
        else:
            values = [row["classes"][cls] for row in per_rep]
        if values:
            class_rollup.append(
                {
                    "class": cls,
                    "kernel_ms_per_pass": statistics.median(
                        value[1] for value in values
                    ),
                    "launches_per_pass": statistics.median(
                        value[0] for value in values
                    ),
                    "wall_ms_per_pass": statistics.median(
                        row["wall_ms"] for row in per_rep
                    ),
                }
            )
    kernel_rollup = []
    for (name, grid), values in sorted(kernel_series.items()):
        kernel_rollup.append(
            {
                "kernel_name": name,
                "grid_shape": grid,
                "class": class_for(name),
                "median_gpu_ms": statistics.median(value[1] for value in values),
                "median_launches": statistics.median(value[0] for value in values),
            }
        )
    attention = next((row for row in class_rollup if row["class"] == "attention"), None)
    attention_metrics = {}
    if attention and attention["launches_per_pass"]:
        attention_ms = attention["kernel_ms_per_pass"]
        launches = attention["launches_per_pass"]
        work_flops = 2 * HEADS * HEAD_DIM * length * length * WORK_LAUNCHES
        attention_metrics = {
            "attention_ms_per_pass": attention_ms,
            "attention_launches_per_pass": launches,
            "attention_ms_per_launch": attention_ms / launches,
            "attention_ms_per_layer": attention_ms / LAYERS,
            "attention_work_flops_model": work_flops,
            "attention_tflop_per_s": (
                work_flops / (attention_ms / 1000) / 1e12 if attention_ms else None
            ),
            "work_model": "2*24*128*prompt_n^2*31; banked Cloudy normalization",
        }
    if not attention_metrics:
        errors.append("ATTENTION_ROLLUP_MISSING")
    wall_median = (
        statistics.median(row["wall_ms"] for row in per_rep) if per_rep else None
    )
    result.update(
        {
            "status": "PARTITION" if not errors else "INSTRUMENT_FINDING",
            "partition_published": not errors,
            "coverage_ratio": coverage,
            "per_rep_coverage": per_rep_coverage,
            "coverage_gate": {
                "status": (
                    "PASS"
                    if not any("COVERAGE" in error for error in errors)
                    else "FAIL"
                ),
                "band": [0.85, 1.0],
            },
            "class_rollup": class_rollup,
            "kernel_rollup": kernel_rollup,
            "per_rep": per_rep,
            "attention_metrics": attention_metrics,
            "prompt_tok_s": length * 1000 / wall_median if wall_median else None,
            "raw_json": str(raw_path.relative_to(root)),
            "raw_json_md5": md5(raw_path),
            "trace": str(paths[0].relative_to(root)),
            "trace_md5": md5(paths[0]),
        }
    )
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / f"{length}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def terminal_text(analysis, root):
    lines = [
        "# R158 reference shape sweep",
        "",
        f"STATUS: {analysis['status']}; PARTITION_PUBLISHED={str(analysis['partition_published']).lower()}; BUILD=false; PRODUCT_CHANGE=NONE; VLLM=UNTOUCHED; PR=NONE; MERGE=NONE.",
    ]
    env = read_env(root / "session.env")
    if env.get("elapsed_s"):
        lines.append(f"ACTUAL_ELAPSED_S={env['elapsed_s']}")
    for length in LENGTHS:
        result = analysis["runs"].get(str(length))
        if not result:
            lines.append(f"LENGTH {length}: INSTRUMENT_FINDING errors=MISSING_RUN")
            continue
        if result["status"] == "PARTITION":
            metrics = result["attention_metrics"]
            lines.append(
                f"LENGTH {length}: coverage={result['coverage_ratio']} attention_ms_per_pass={metrics['attention_ms_per_pass']} "
                f"attention_launches_per_pass={metrics['attention_launches_per_pass']} attention_ms_per_launch={metrics['attention_ms_per_launch']} "
                f"attention_ms_per_layer={metrics['attention_ms_per_layer']} attention_tflop_per_s={metrics['attention_tflop_per_s']} "
                f"prompt_tok_s={result['prompt_tok_s']}"
            )
        else:
            lines.append(
                f"LENGTH {length}: INSTRUMENT_FINDING errors={json.dumps(result['errors'], sort_keys=True)}"
            )
    reads = analysis["pre_registered_reads"]
    lines.append("READ_A " + json.dumps(reads["read_a"], sort_keys=True))
    lines.append("READ_B " + json.dumps(reads["read_b"], sort_keys=True))
    lines.append("READ_C " + json.dumps(reads["read_c"], sort_keys=True))
    lines.append("OUTCOME " + json.dumps(reads["outcome"], sort_keys=True))
    lines.append(
        "SCOPE: no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--only", type=int, choices=LENGTHS)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.only:
        result = analyze_run(root, args.only)
        print(
            json.dumps(
                {
                    "length": args.only,
                    "status": result["status"],
                    "coverage": result["coverage_ratio"],
                    "errors": result["errors"],
                },
                sort_keys=True,
            )
        )
        return 0 if result["status"] == "PARTITION" else 1
    runs = {}
    for length in LENGTHS:
        if (root / "runs" / str(length)).exists():
            runs[str(length)] = analyze_run(root, length)
    missing = [length for length in LENGTHS if str(length) not in runs]
    all_pass = not missing and all(
        result["status"] == "PARTITION" for result in runs.values()
    )
    rates = [
        runs[str(length)]["attention_metrics"].get("attention_tflop_per_s")
        for length in LENGTHS
        if str(length) in runs and runs[str(length)]["status"] == "PARTITION"
    ]
    read_c_arms = sorted(
        set(
            [
                length
                for length in LENGTHS
                if str(length) not in runs or runs[str(length)]["status"] != "PARTITION"
            ]
            + missing
        )
    )
    read_c = {
        "status": "INSTRUMENT_FINDING" if read_c_arms or missing else "PASS",
        "arms": read_c_arms,
        "reason": "coverage_gate_or_incomplete_run",
    }
    read_a = {"met": False, "status": "NO_SENTENCE"}
    read_b = {"met": False, "status": "NO_SENTENCE"}
    outcome = {
        "label": "NO_SHAPE_SENTENCE",
        "reason": "coverage_gate_or_incomplete_run",
    }
    if all_pass:
        median_rate = statistics.median(rates)
        max_deviation = max(abs(rate / median_rate - 1.0) for rate in rates)
        range_ratio = max(rates) / min(rates)
        read_a = {
            "met": max_deviation <= 0.20,
            "max_relative_deviation_from_median": max_deviation,
            "threshold": 0.20,
        }
        read_b = {
            "met": range_ratio > 2.0,
            "max_min_rate_ratio": range_ratio,
            "threshold": 2.0,
        }
        read_c = {"status": "PASS", "arms": [], "reason": "all_coverage_gates_passed"}
        if read_a["met"]:
            outcome = {
                "label": "SHAPE_UNIFORM_KERNEL_QUALITY_DEFECT",
                "restructure_target_tflops_per_s": 19.0,
                "build_funded": False,
            }
        elif read_b["met"]:
            outcome = {
                "label": "SHAPE_BOUND_SPLIT_BY_LENGTH",
                "campaign_split_by_length": True,
                "retile_parking_reread": True,
                "build_funded": False,
            }
        else:
            outcome = {"label": "INDETERMINATE", "build_funded": False}
    analysis = {
        "status": "PARTITION" if all_pass else "INSTRUMENT_FINDING",
        "partition_published": all_pass,
        "root": ".",
        "runs": runs,
        "missing_lengths": missing,
        "pre_registered_reads": {
            "read_a": read_a,
            "read_b": read_b,
            "read_c": read_c,
            "outcome": outcome,
            "rates_tflops_per_s": rates,
        },
        "provenance": read_env(root / "provenance.env"),
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (root / "terminal.md").write_text(terminal_text(analysis, root))
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "partition_published": all_pass,
                "missing_lengths": missing,
                "outcome": outcome,
            },
            sort_keys=True,
        )
    )
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
