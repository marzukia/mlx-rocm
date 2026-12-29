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
        if not row.get("warmup") and row.get("prompt_n") == 1022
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


def within_arm_contamination(arm):
    reps = arm.get("per_rep", [])
    if len(reps) < 2:
        return []
    split = len(reps) // 2
    left_reps, right_reps = reps[:split], reps[split:]

    def rows_by_key(rep):
        return {
            (row["kernel_name"], row["grid_shape"]): row for row in rep["kernel_rows"]
        }

    left_rows = [rows_by_key(rep) for rep in left_reps]
    right_rows = [rows_by_key(rep) for rep in right_reps]
    keys = sorted({key for rows in left_rows + right_rows for key in rows})
    output = []
    for key in keys:
        left_values = [rows[key]["gpu_ms"] for rows in left_rows if key in rows]
        right_values = [rows[key]["gpu_ms"] for rows in right_rows if key in rows]
        left_ms = statistics.median(left_values) if left_values else None
        right_ms = statistics.median(right_values) if right_values else None
        ratio = right_ms / left_ms if left_ms else None
        movement = abs(ratio - 1.0) if ratio is not None else None
        name, grid = key
        cls = class_for(name)
        output.append(
            {
                "kernel_name": name,
                "grid_shape": grid,
                "class": cls,
                "untouched_class": cls == "other",
                "control_ms_per_pass": left_ms,
                "candidate_ms_per_pass": right_ms,
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    return output


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r152_analyze.py PROFILED_ROOT ANCHOR_FORM_RESULT")
    root = Path(sys.argv[1]).resolve()
    anchor_path = Path(sys.argv[2]).resolve()
    arm = analyze_arm(root, "profiled-a")
    errors = [f"profiled-a:{error}" for error in arm["errors"]]
    anchor = json.loads(anchor_path.read_text())
    if anchor.get("status") != "PASS":
        errors.append("ANCHOR_FORM_CROSSCHECK_FAIL")
    for row in arm.get("class_rollup", []):
        launches = row.get("launches_per_pass") or 0
        row["ms_per_launch"] = (
            row["kernel_ms_per_pass"] / launches if launches else None
        )
        row["launch_rate_per_s"] = (
            1000.0 / row["ms_per_launch"] if row["ms_per_launch"] else None
        )
    contamination_rows = within_arm_contamination(arm)
    contaminated = any(
        row["contaminated"] and row["untouched_class"] for row in contamination_rows
    )
    classes = {row["class"]: row for row in arm.get("class_rollup", [])}
    attention_ms = classes.get("attention", {}).get("kernel_ms_per_pass")
    total_ms = classes.get("total", {}).get("kernel_ms_per_pass")
    attention_share = (
        attention_ms / total_ms if attention_ms is not None and total_ms else None
    )
    phi4_classes = {"matrix": 62.094784, "attention": 9.444851, "other": 15.0526345}
    phi4_share = phi4_classes["attention"] / sum(phi4_classes.values())
    reads = {
        "evaluation_arm": "profiled-a",
        "attention_share": attention_share,
        "phi4_reference_attention_share": phi4_share,
        "read_a": {
            "threshold_absolute_difference": 0.03,
            "met": attention_share is not None
            and abs(attention_share - phi4_share) <= 0.03,
            "difference": (
                abs(attention_share - phi4_share)
                if attention_share is not None
                else None
            ),
            "interpretation": "reference_uniformly_efficient_our_tax_shape_independent",
        },
        "read_b": {
            "threshold": 0.18,
            "met": attention_share is not None and attention_share >= 0.18,
            "interpretation": "llama32_reference_weak_on_shape_phi4_strongest_case",
        },
        "read_c": {
            "coverage_gate": arm.get("coverage_gate", {}).get("status"),
            "anchor_form_status": anchor.get("status"),
            "instrument_finding": bool(errors),
            "replacement": "sampled in-model timer build",
        },
    }
    provenance = read_env(root / "provenance.env")
    for key, path in {
        "command_txt_md5": root / "command.txt",
        "profiled_a_raw_json_md5": root / "raw" / "reference-profiled-a.json",
    }.items():
        if path.exists():
            provenance[key] = md5(path)
    result = {
        "status": "PARTITION" if not errors else "INSTRUMENT_FINDING",
        "partition_published": not errors,
        "errors": errors,
        "arms": {"profiled-a": arm},
        "anchor_form": anchor,
        "contamination": {
            "method": "WITHIN_ARM_STEADY_REP_SPLIT",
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
        "pre_registered_reads": reads,
        "provenance": provenance,
        "frozen_anchor": {
            "expected_tok_s": 8448.6,
            "repoint": False,
            "denominator_changed": False,
        },
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    r152_caveats = {
        "prompt_n_match": False,
        "prompt_n": 1021,
        "expected_prompt_n": 1022,
        "regenerated_analysis": True,
        "bank_note": "evidence/p13-1218/r152-reference/bank-note.md",
    }
    result["r152_denominator_caveats"] = r152_caveats
    result["arms"]["profiled-a"]["r152_denominator_caveats"] = r152_caveats
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "profiled-a.json").write_text(
        json.dumps(arm, indent=2, sort_keys=True) + "\n"
    )
    lines = ["# R152 llama32 reference partition terminal", ""]
    lines.append(
        f"STATUS: {result['status']}; PARTITION_PUBLISHED={str(result['partition_published']).lower()}; BUILD=false; PRODUCT_CHANGE=NONE."
    )
    lines.append("PROVENANCE " + json.dumps(provenance, sort_keys=True))
    lines.append("ANCHOR_FORM " + json.dumps(anchor, sort_keys=True))
    lines.append(
        "FROZEN_ANCHOR expected_tok_s=8448.6 repoint=false denominator_changed=false"
    )
    for row in arm.get("class_rollup", []):
        lines.append(
            f"CLASS arm=profiled-a class={row['class']} kernel_ms_per_pass={row['kernel_ms_per_pass']} launches_per_pass={row['launches_per_pass']} ms_per_launch={row.get('ms_per_launch')} launch_rate_per_s={row.get('launch_rate_per_s')} wall_ms_per_pass={row['wall_ms_per_pass']}"
        )
    lines.append(
        f"COVERAGE arm=profiled-a ratio={arm.get('coverage_ratio')} per_rep_min={min(arm.get('per_rep_coverage', [None]))} per_rep_max={max(arm.get('per_rep_coverage', [None]))} band=0.85-1.0 status={arm.get('coverage_gate', {}).get('status')}"
    )
    contamination_result = result["contamination"]
    lines.append(
        f"CONTAMINATION method={contamination_result['method']} label={contamination_result['label']} threshold_movement_ratio=0.03"
    )
    for row in contamination_result["rows"]:
        if row.get("contaminated") and row.get("untouched_class"):
            lines.append(
                f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']} contaminated=true"
            )
    lines.append(
        f"UNTOUCHED_KERNEL_ROWS={len(contamination_result['untouched_rows'])} CONTAMINATED_ROWS={sum(bool(row['contaminated']) for row in contamination_result['rows'])}"
    )
    lines.append("PRE_REGISTERED_READS " + json.dumps(reads, sort_keys=True))
    lines.append(
        "SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE."
    )
    caveat = " R152_CAVEATS prompt_n_match=false (1021 versus expected 1022); regenerated_analysis=true; see evidence/p13-1218/r152-reference/bank-note.md."
    lines = [
        (
            line + caveat
            if line.startswith(
                (
                    "PROVENANCE ",
                    "ANCHOR_FORM ",
                    "FROZEN_ANCHOR ",
                    "CLASS ",
                    "COVERAGE ",
                    "PRE_REGISTERED_READS ",
                )
            )
            else line
        )
        for line in lines
    ]
    lines[3:3] = [
        "CAVEAT prompt_n_match=false: the anchor-form prompt_n=1021 does not match expected prompt_n=1022.",
        "CAVEAT regenerated_analysis=true: the active analysis.json and terminal.md were regenerated from the scrubbed bank; see bank-note.md and analyzer-bank.log.",
    ]
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        if line and not line.startswith("#"):
            print(line, flush=True)
    return 0 if result["partition_published"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
