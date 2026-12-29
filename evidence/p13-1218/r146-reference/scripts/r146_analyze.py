#!/usr/bin/env python3
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CLASSES = ("matrix", "attention", "other")
CANDIDATE_SCALED_MS = {"matrix": 84.45, "attention": 33.24, "other": 19.45}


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


def trace_paths(directory):
    return sorted(Path(directory).rglob("*_kernel_trace.csv"))


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def grid_shape(row):
    return row.get("Grid_Size") or " ".join(
        row.get("Grid_Size_" + axis, "") for axis in "XYZ"
    )


def analyze_arm(root, mode):
    raw_path = root / "raw" / f"reference-{mode}.json"
    payload = json.loads(raw_path.read_text())
    records = [
        row
        for row in payload.get("records", [])
        if not row.get("warmup") and row.get("prompt_n") == 978
    ]
    paths = trace_paths(root / "traces" / mode)
    errors = []
    if len(records) != 9:
        errors.append(f"STEADY_RECORD_COUNT={len(records)}")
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
    coverage_values = [
        row["coverage_ratio"] for row in per_rep if row["coverage_ratio"] is not None
    ]
    profile_total = sum(row["wall_ms"] for row in per_rep)
    gpu_total = sum(row["gpu_total_ms"] for row in per_rep)
    coverage = gpu_total / profile_total if profile_total else None
    if not per_rep:
        errors.append("NO_SELECTED_RECORDS")
    if coverage is None or not 0.85 <= coverage <= 1.0:
        errors.append("COVERAGE_OUT_OF_BAND")
    if any(value is None or not 0.85 <= value <= 1.0 for value in coverage_values):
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
    return {
        "errors": errors,
        "trace": str(paths[0]),
        "trace_md5": md5(paths[0]),
        "raw_json_md5": md5(raw_path),
        "raw_kernel_rows": len(rows),
        "per_rep": per_rep,
        "coverage_ratio": coverage,
        "per_rep_coverage": coverage_values,
        "coverage_gate": {
            "status": (
                "PASS" if not any("COVERAGE" in error for error in errors) else "FAIL"
            ),
            "band": [0.85, 1.0],
        },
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
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: r146_analyze.py PROFILED_ROOT ANCHOR_FORM_RESULT R143_ANCHOR_RESULT"
        )
    root = Path(sys.argv[1]).resolve()
    anchor_form_path = Path(sys.argv[2]).resolve()
    r143_path = Path(sys.argv[3]).resolve()
    arms = {mode: analyze_arm(root, mode) for mode in ("profiled-a", "profiled-b")}
    errors = [
        f"{mode}:{error}" for mode, arm in arms.items() for error in arm["errors"]
    ]
    anchor_form = json.loads(anchor_form_path.read_text())
    r143_anchor = json.loads(r143_path.read_text())
    if anchor_form.get("status") != "PASS":
        errors.append("ANCHOR_FORM_CROSSCHECK_FAIL")
    contamination_rows = []
    if not errors:
        contamination_rows = contamination(arms["profiled-a"], arms["profiled-b"])
    contaminated = any(
        row["contaminated"] and row["untouched_class"] for row in contamination_rows
    )
    reference_classes = {}
    for cls in CLASSES:
        values = []
        for arm in arms.values():
            values.extend(
                row["kernel_ms_per_pass"]
                for row in arm.get("class_rollup", [])
                if row["class"] == cls
            )
        if values:
            reference_classes[cls] = statistics.median(values)
    gaps = {}
    for cls, candidate_ms in CANDIDATE_SCALED_MS.items():
        reference_ms = reference_classes.get(cls)
        gaps[cls] = {
            "candidate_scaled_ms": candidate_ms,
            "reference_kernel_ms_per_pass": reference_ms,
            "signed_gap_ms": (
                candidate_ms - reference_ms if reference_ms is not None else None
            ),
            "absolute_gap_ms": (
                abs(candidate_ms - reference_ms) if reference_ms is not None else None
            ),
            "at_or_above_20ms": (
                abs(candidate_ms - reference_ms) >= 20
                if reference_ms is not None
                else False
            ),
        }
    eligible = [
        cls
        for cls in ("matrix", "attention")
        if gaps.get(cls, {}).get("at_or_above_20ms")
    ]
    larger = max(
        ("matrix", "attention"),
        key=lambda cls: (
            gaps[cls]["absolute_gap_ms"]
            if gaps[cls]["absolute_gap_ms"] is not None
            else -1
        ),
    )
    provenance = read_env(root / "provenance.env")
    for key, path in {
        "command_txt_md5": root / "command.txt",
        "profiled_a_raw_json_md5": root / "raw" / "reference-profiled-a.json",
        "profiled_b_raw_json_md5": root / "raw" / "reference-profiled-b.json",
    }.items():
        if path.exists():
            provenance[key] = md5(path)
    result = {
        "status": "PARTITION" if not errors else "INSTRUMENT_FINDING",
        "partition_published": not errors,
        "errors": errors,
        "arms": arms,
        "forms": {
            "prompt_only_max_tokens_1": {
                "source": str(r143_path),
                "source_md5": md5(r143_path),
                "original_anchor_gate": r143_anchor.get("status"),
                "cloudy_vehicle_proven": True,
                "gate_mis_specified": True,
                "prompt_n": r143_anchor.get("prompt_n"),
                "median_prompt_ms": r143_anchor.get("median_prompt_ms"),
                "tok_s": r143_anchor.get("tok_s"),
            },
            "generation_attached_cli_n512_threads8": {
                "source": str(anchor_form_path),
                "source_md5": md5(anchor_form_path),
                **anchor_form,
            },
        },
        "frozen_anchor": {
            "expected_tok_s": 9609.1,
            "repoint": False,
            "denominator_changed": False,
        },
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
        "pre_registered_reads": {
            "candidate_scaled_to_wall_ms": CANDIDATE_SCALED_MS,
            "reference_kernel_ms_per_pass": reference_classes,
            "gaps": gaps,
            "shortfall_range_ms": [24, 28],
            "class_threshold_ms": 20,
            "classes_at_or_above_threshold": eligible,
            "larger_absolute_gap_class": larger,
            "combination_required": not eligible,
            "named_alternates": ["outside-kernel", "staging path"],
            "retarget_owner": "cloudy",
        },
        "provenance": provenance,
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    for mode, arm in arms.items():
        (results_dir / f"{mode}.json").write_text(
            json.dumps(arm, indent=2, sort_keys=True) + "\n"
        )
    lines = ["# R146 reference partition terminal", ""]
    lines.append(
        f"STATUS: {result['status']}; PARTITION_PUBLISHED={str(result['partition_published']).lower()}; BUILD=false; PRODUCT_CHANGE=NONE."
    )
    lines.append("PROVENANCE " + json.dumps(result["provenance"], sort_keys=True))
    for form_name, form in result["forms"].items():
        lines.append(f"FORM {form_name}: " + json.dumps(form, sort_keys=True))
    lines.append(
        "FROZEN_ANCHOR expected_tok_s=9609.1 repoint=false denominator_changed=false"
    )
    for mode, arm in arms.items():
        for row in arm.get("class_rollup", []):
            lines.append(
                f"CLASS arm={mode} class={row['class']} kernel_ms_per_pass={row['kernel_ms_per_pass']} launches_per_pass={row['launches_per_pass']} wall_ms_per_pass={row['wall_ms_per_pass']}"
            )
        lines.append(
            f"COVERAGE arm={mode} ratio={arm.get('coverage_ratio')} per_rep_min={min(arm.get('per_rep_coverage', [None]))} per_rep_max={max(arm.get('per_rep_coverage', [None]))} band=0.85-1.0 status={arm.get('coverage_gate', {}).get('status')}"
        )
    contamination_result = result["contamination"]
    lines.append(
        f"CONTAMINATION label={contamination_result['label']} threshold_movement_ratio=0.03"
    )
    for row in contamination_result["rows"]:
        if row.get("contaminated") and row.get("untouched_class"):
            lines.append(
                f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']} contaminated=true"
            )
    lines.append(
        f"UNTOUCHED_KERNEL_ROWS={len(contamination_result['untouched_rows'])} CONTAMINATED_ROWS={sum(bool(row['contaminated']) for row in contamination_result['rows'])}"
    )
    reads = result["pre_registered_reads"]
    lines.append("PRE_REGISTERED_GAPS " + json.dumps(reads["gaps"], sort_keys=True))
    lines.append(
        f"PRE_REGISTERED_READ larger_absolute_gap_class={reads['larger_absolute_gap_class']} classes_at_or_above_20ms={reads['classes_at_or_above_threshold']} combination_required={str(reads['combination_required']).lower()} shortfall_range_ms=24-28 retarget_owner=cloudy"
    )
    lines.append(
        "SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE."
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        if line and not line.startswith("#"):
            print(line, flush=True)
    return 0 if result["partition_published"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
