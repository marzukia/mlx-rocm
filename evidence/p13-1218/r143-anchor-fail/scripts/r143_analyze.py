#!/usr/bin/env python3
import csv
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

CLASSES = ("matrix", "attention", "other")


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


def steady_records(path):
    payload = json.loads(Path(path).read_text())
    return [
        row
        for row in payload.get("records", [])
        if not row.get("warmup") and row.get("prompt_n") == 978
    ]


def trace_paths(directory):
    return sorted(Path(directory).rglob("*_kernel_trace.csv"))


def trace_rows(path):
    with Path(path).open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def analyze_arm(raw_path, trace_dir):
    errors = []
    records = steady_records(raw_path)
    paths = trace_paths(trace_dir)
    if not records:
        errors.append("NO_NORMALIZED_REPS")
    if len(paths) != 1:
        errors.append(f"TRACE_CSV_COUNT={len(paths)}")
        return {
            "errors": errors,
            "per_rep": [],
            "class_rollup": [],
            "kernel_rollup": [],
            "coverage_ratio": None,
        }
    rows = trace_rows(paths[0])
    offset = time.time_ns() - time.monotonic_ns()
    per_rep = []
    kernel_series = defaultdict(list)
    for record in records:
        start = record["start_ns"]
        end = record["end_ns"]
        if start > 10**18:
            start -= offset
            end -= offset
        classes = {name: [0, 0.0] for name in CLASSES}
        kernels = {}
        for row in rows:
            row_start = int(row["Start_Timestamp"])
            if not start <= row_start <= end:
                continue
            name = row.get("Kernel_Name") or "(unnamed)"
            duration = max(0, int(row["End_Timestamp"]) - row_start) / 1e6
            cls = class_for(name)
            classes[cls][0] += 1
            classes[cls][1] += duration
            grid = row.get("Grid_Size") or row.get("Grid") or ""
            key = (name, grid)
            if key not in kernels:
                kernels[key] = [0, 0.0]
            kernels[key][0] += 1
            kernels[key][1] += duration
        wall = float(record.get("http_wall_ms") or record["prompt_ms"])
        total = sum(value[1] for value in classes.values())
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
                "coverage_ratio": total / wall if wall else None,
            }
        )
        for key, value in kernels.items():
            kernel_series[key].append(value)
    if not per_rep:
        errors.append("NO_SELECTED_RECORDS")
    coverage = None
    if per_rep:
        profile_total = sum(row["wall_ms"] for row in per_rep)
        gpu_total = sum(row["gpu_total_ms"] for row in per_rep)
        coverage = gpu_total / profile_total if profile_total else None
        if coverage is None or not 0.85 <= coverage <= 1.0:
            errors.append("COVERAGE_OUT_OF_BAND")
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
    return {
        "errors": errors,
        "trace": str(paths[0]),
        "raw_kernel_rows": len(rows),
        "per_rep": per_rep,
        "coverage_ratio": coverage,
        "class_rollup": class_rollup,
        "kernel_rollup": kernel_rollup,
    }


def contamination(control, candidate):
    left = {
        (row["kernel_name"], row["grid_shape"]): row
        for row in control.get("kernel_rollup", [])
    }
    right = {
        (row["kernel_name"], row["grid_shape"]): row
        for row in candidate.get("kernel_rollup", [])
    }
    output = []
    for key in sorted(set(left) | set(right)):
        a = left.get(key)
        b = right.get(key)
        control_ms = a["median_gpu_ms"] if a else None
        candidate_ms = b["median_gpu_ms"] if b else None
        ratio = (
            candidate_ms / control_ms
            if control_ms and candidate_ms is not None
            else None
        )
        movement = abs(ratio - 1.0) if ratio is not None else None
        name, grid = key
        cls = class_for(name)
        output.append(
            {
                "kernel_name": name,
                "grid_shape": grid,
                "class": cls,
                "untouched_class": cls == "other",
                "control_ms_per_pass": control_ms,
                "candidate_ms_per_pass": candidate_ms,
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    return output


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r143_analyze.py ROOT")
    root = Path(sys.argv[1]).resolve()
    anchor_path = root / "anchor.json"
    anchor = (
        json.loads(anchor_path.read_text())
        if anchor_path.exists()
        else {"status": "FAIL", "error": "anchor.json missing"}
    )
    provenance = read_env(root / "provenance.env")
    command_path = root / "command.txt"
    commands = command_path.read_text().splitlines() if command_path.exists() else []
    result = {
        "status": "ANCHOR_GATE_FAIL",
        "partition_published": False,
        "anchor": anchor,
        "provenance": provenance,
        "commands": commands,
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    arms = {}
    contamination_rows = []
    if anchor.get("status") == "PASS":
        for mode in ("profiled-a", "profiled-b"):
            arms[mode] = analyze_arm(
                root / "raw" / f"reference-{mode}.json", root / "traces" / mode
            )
        errors = [
            f"{mode}:{error}" for mode, arm in arms.items() for error in arm["errors"]
        ]
        if not errors:
            contamination_rows = contamination(arms["profiled-a"], arms["profiled-b"])
        contaminated = any(
            row["contaminated"] and row["untouched_class"] for row in contamination_rows
        )
        result.update(
            {
                "status": "INSTRUMENT_FINDING" if errors else "PARTITION",
                "partition_published": not errors,
                "arms": arms,
                "errors": errors,
                "contamination": {
                    "label": (
                        "CONTAMINATED_FOR_CLASS_PRICING"
                        if contaminated
                        else "CLEAN_FOR_CLASS_PRICING"
                    ),
                    "threshold_movement_ratio": 0.03,
                    "rows": contamination_rows,
                    "untouched_rows": [
                        row for row in contamination_rows if row["untouched_class"]
                    ],
                },
            }
        )
    else:
        result["contamination"] = {"label": "NOT_EVALUATED", "rows": []}
    for key, path in {
        "anchor_json_md5": anchor_path,
        "command_txt_md5": command_path,
        "provenance_env_md5": root / "provenance.env",
    }.items():
        if path.exists():
            result["provenance"][key] = md5(path)
    for mode in ("unprofiled", "profiled-a", "profiled-b"):
        path = root / "raw" / f"reference-{mode}.json"
        if path.exists():
            result["provenance"][f"reference_{mode.replace('-', '_')}_json_md5"] = md5(
                path
            )
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = ["# R143 reference-vehicle terminal", ""]
    lines.append(
        f"ANCHOR_GATE status={anchor.get('status')} prompt_n={anchor.get('prompt_n')} steady_n={anchor.get('steady_n')} median_prompt_ms={anchor.get('median_prompt_ms')} tok_s={anchor.get('tok_s')} expected_tok_s={anchor.get('expected_tok_s')} tolerance={anchor.get('tolerance')}"
    )
    lines.append(
        f"STATUS: {result['status']}; PARTITION_PUBLISHED={str(result['partition_published']).lower()}."
    )
    for mode, arm in arms.items():
        for row in arm.get("class_rollup", []):
            lines.append(
                f"CLASS arm={mode} class={row['class']} kernel_ms_per_pass={row['kernel_ms_per_pass']} launches_per_pass={row['launches_per_pass']} wall_ms_per_pass={row['wall_ms_per_pass']} kernel_ms_vs_wall_ms=PROFILER_KERNEL_MS_VS_HTTP_WALL_MS"
            )
        lines.append(
            f"COVERAGE arm={mode} ratio={arm.get('coverage_ratio')} band=0.85-1.0"
        )
    contamination_summary = result.get("contamination", {})
    lines.append(
        f"CONTAMINATION label={contamination_summary.get('label')} threshold_movement_ratio=0.03"
    )
    for row in contamination_summary.get("rows", []):
        if row.get("contaminated") and row.get("untouched_class"):
            lines.append(
                f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']}"
            )
    lines.append(
        f"UNTOUCHED_KERNEL_ROWS={len(contamination_summary.get('untouched_rows', []))} CONTAMINATED_ROWS={sum(bool(row.get('contaminated')) for row in contamination_summary.get('rows', []))}"
    )
    lines.append(
        "DIGEST "
        + " ".join(f"{key}={value}" for key, value in sorted(provenance.items()))
    )
    lines.extend(f"COMMAND {command}" for command in commands)
    lines.append(
        "SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE."
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        if line and not line.startswith("#"):
            print(line, flush=True)
    return 0 if result["status"] == "PARTITION" else 1


if __name__ == "__main__":
    raise SystemExit(main())
