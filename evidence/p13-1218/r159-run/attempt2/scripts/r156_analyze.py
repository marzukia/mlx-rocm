#!/usr/bin/env python3
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
FACE = sys.argv[2]
UNPROFILED = sys.argv[3]
PROFILED = sys.argv[4]
EXPECTED_WHEEL = sys.argv[5]
LAYERS = int(sys.argv[6])


def class_for(name):
    lowered = name.lower()
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in ("dequant", "copy_", "copybuffer", "slice_", "gather_", "staging")
    ):
        return "dequant_staging"
    if any(
        token in lowered
        for token in ("qmv", "qmm", "quantized", "matmul", "gemm", "cijk", "gemv")
    ):
        return "matrix_dense"
    return "other"


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def grid_for(row):
    return tuple(
        int(row.get(key, 1) or 1)
        for key in ("Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z")
    )


def median(values):
    return statistics.median(values) if values else None


def read_trace(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def summarize(rows):
    kernels = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    classes = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        grid = grid_for(row)
        key = (name, grid)
        ms = duration_ms(row)
        cls = class_for(name)
        kernels[key]["gpu_ms"] += ms
        kernels[key]["launches"] += 1
        classes[cls]["gpu_ms"] += ms
        classes[cls]["launches"] += 1
    return kernels, classes


def kernel_rows(kernels):
    return [
        {
            "kernel_name": key[0],
            "grid_shape": "x".join(map(str, key[1])),
            "gpu_ms": value["gpu_ms"],
            "launches": value["launches"],
        }
        for key, value in sorted(kernels.items(), key=str)
    ]


def class_rows(classes):
    return [
        {"class": key, "gpu_ms": value["gpu_ms"], "launches": value["launches"]}
        for key, value in sorted(classes.items())
    ]


def route_counters(record):
    keys = (
        "hits",
        "inserts",
        "evictions",
        "cache_peak",
        "cap",
        "effective_cap",
        "resident_entries",
        "resident_bytes",
    )
    return {key: record.get(key) for key in keys}


def rollup(per_rep, field):
    keys = sorted({key for rep in per_rep for key in rep[field]}, key=str)
    output = []
    for key in keys:
        values = [
            rep[field].get(key, {"gpu_ms": 0.0, "launches": 0}) for rep in per_rep
        ]
        row = {
            "key": key,
            "median_gpu_ms": median([value["gpu_ms"] for value in values]),
            "median_launches": median([value["launches"] for value in values]),
        }
        if key in ("attention", "total") or (
            isinstance(key, tuple) and "attention" in class_for(key[0])
        ):
            row["ms_per_launch"] = (
                row["median_gpu_ms"] / row["median_launches"]
                if row["median_launches"]
                else None
            )
            row["ms_per_layer"] = row["median_gpu_ms"] / LAYERS if LAYERS else None
        output.append(row)
    return output


def within_arm_contamination(per_rep):
    if len(per_rep) < 2:
        return []
    split = len(per_rep) // 2
    left_reps, right_reps = per_rep[:split], per_rep[split:]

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
        left_ms = median(left_values)
        right_ms = median(right_values)
        ratio = right_ms / left_ms if left_ms else None
        movement = abs(ratio - 1.0) if ratio is not None else None
        name, grid = key
        cls = class_for(name)
        output.append(
            {
                "kernel_name": name,
                "grid_shape": grid,
                "class": cls,
                "untouched_class": cls not in ("attention", "matrix_dense"),
                "control_ms_per_pass": left_ms,
                "candidate_ms_per_pass": right_ms,
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    return output


def json_safe(value):
    if isinstance(value, dict):
        return {
            (
                json.dumps(key, sort_keys=True) if isinstance(key, tuple) else str(key)
            ): json_safe(child)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(child) for child in value]
    return value


def main():
    plain = json.loads((ROOT / "results" / f"{UNPROFILED}.json").read_text())
    profile = json.loads((ROOT / "results" / f"{PROFILED}.json").read_text())
    errors = []
    for label, payload in (("unprofiled", plain), ("profiled", profile)):
        if payload.get("wheel_so_md5") != EXPECTED_WHEEL:
            errors.append(f"{label}:WHEEL_MD5_MISMATCH")
        if (
            not payload.get("valid")
            or not payload.get("complete")
            or not payload.get("stream_stable")
            or not payload.get("counter_layout_valid")
        ):
            errors.append(f"{label}:ARM_VALIDITY_FAIL")
        if payload.get("steady", {}).get("n") != 9:
            errors.append(f"{label}:STEADY_COUNT_{payload.get('steady', {}).get('n')}")
    trace_root = ROOT / "traces" / PROFILED
    if not trace_root.exists():
        trace_root = ROOT / "traces"
    traces = sorted(trace_root.rglob("*_kernel_trace.csv"))
    if len(traces) > 1:
        face_token = FACE.split("-")[0]
        traces = [path for path in traces if face_token in path.name]
    if len(traces) != 1:
        errors.append(f"PROFILER_CSV_COUNT_{len(traces)}")
        traces = []
    rows = read_trace(traces[0]) if traces else []
    plain_by_rep = {record["rep"]: record for record in plain.get("reps", [])}
    per_rep = []
    for record in profile.get("reps", []):
        if record.get("cold") or record.get("error"):
            continue
        plain_record = plain_by_rep.get(record["rep"])
        if plain_record is None:
            errors.append(f"REP_{record['rep']}:UNPROFILED_COUNTERPART_MISSING")
            continue
        if record.get("stream_sha") != plain_record.get("stream_sha"):
            errors.append(f"REP_{record['rep']}:OUTPUT_STREAM_MISMATCH")
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        if not selected:
            errors.append(f"REP_{record['rep']}:PROFILER_ZERO_ROWS")
            continue
        kernels, classes = summarize(selected)
        gpu_ms = sum(value["gpu_ms"] for value in kernels.values())
        per_rep.append(
            {
                "rep": record["rep"],
                "kernel_rows": kernel_rows(kernels),
                "class_rows": class_rows(classes),
                "kernel_map": kernels,
                "class_map": classes,
                "gpu_ms": gpu_ms,
                "profiled_wall_ms": record["wall_ms"],
                "unprofiled_wall_ms": plain_record["wall_ms"],
                "coverage_ratio": (
                    gpu_ms / record["wall_ms"] if record["wall_ms"] else None
                ),
                "route_counters": route_counters(plain_record),
                "stream_sha": record.get("stream_sha"),
            }
        )
    if not per_rep:
        errors.append("NO_NORMALIZED_REPS")
    coverage = None
    per_rep_coverage = [rep["coverage_ratio"] for rep in per_rep]
    if per_rep:
        profile_total = sum(rep["profiled_wall_ms"] for rep in per_rep)
        gpu_total = sum(rep["gpu_ms"] for rep in per_rep)
        coverage = gpu_total / profile_total if profile_total else None
        if coverage is None or not 0.85 <= coverage <= 1.0:
            errors.append("COVERAGE_OUT_OF_BAND")
        if any(value is None or not 0.85 <= value <= 1.0 for value in per_rep_coverage):
            errors.append("PER_REP_COVERAGE_OUT_OF_BAND")
    class_rollup = rollup(per_rep, "class_map") if per_rep else []
    kernel_rollup = rollup(per_rep, "kernel_map") if per_rep else []
    contamination_rows = within_arm_contamination(per_rep)
    contaminated = any(
        row["contaminated"] and row["untouched_class"] for row in contamination_rows
    )
    status = "INSTRUMENT_FINDING" if errors else "PARTITION"
    result = {
        "status": status,
        "partition_published": not errors,
        "face": FACE,
        "layers": LAYERS,
        "wheel_md5": EXPECTED_WHEEL,
        "pass_definition": "identity_run_gen_tokens_1; one measured rep is one pass; cold rep excluded",
        "form": {
            "unprofiled": plain.get("job_form"),
            "profiled": profile.get("job_form"),
            "label": "prefill+1 decode step",
        },
        "runs": {"unprofiled": UNPROFILED, "profiled": PROFILED},
        "errors": errors,
        "plain": plain,
        "profile": profile,
        "trace": str(traces[0]) if traces else None,
        "per_rep": per_rep,
        "coverage_ratio": coverage,
        "per_rep_coverage": per_rep_coverage,
        "coverage_gate": {
            "band": [0.85, 1.0],
            "status": (
                "PASS" if not any("COVERAGE" in error for error in errors) else "FAIL"
            ),
        },
        "class_rollup": class_rollup,
        "kernel_rollup": kernel_rollup,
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
        "scope": {
            "build": False,
            "product_change": "NONE",
            "vllm": "UNTOUCHED",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"STATUS: {status}; PARTITION_PUBLISHED={str(not errors).lower()}; FACE={FACE}; LAYERS={LAYERS}; WHEEL_MD5={EXPECTED_WHEEL}",
        f"FORM unprofiled={plain.get('job_form')} label=prefill+1 decode step",
        f"FORM profiled={profile.get('job_form')} label=prefill+1 decode step",
        "PASS_DEFINITION identity_run_gen_tokens_1; cold rep excluded; steady_n=9",
    ]
    for label, payload in (("unprofiled", plain), ("profiled", profile)):
        steady = payload.get("steady", {})
        lines.append(
            f"ARM {label} complete={payload.get('complete')} stream_stable={payload.get('stream_stable')} counter_layout_valid={payload.get('counter_layout_valid')} steady_n={steady.get('n')} median_wall_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')}"
        )
    counters = [rep["route_counters"] for rep in per_rep]
    lines.append(f"ROUTE_COUNTERS per_rep={json.dumps(counters, sort_keys=True)}")
    lines.append(
        f"STREAM_SHA per_rep={json.dumps([rep['stream_sha'] for rep in per_rep])}"
    )
    for row in class_rollup:
        if row["key"] == "attention":
            lines.append(
                f"CLASS attention kernel_ms_per_pass={row['median_gpu_ms']} launches_per_pass={row['median_launches']} ms_per_launch={row.get('ms_per_launch')} ms_per_layer={row.get('ms_per_layer')} wall_ms_per_pass={median([rep['unprofiled_wall_ms'] for rep in per_rep])}"
            )
    for row in kernel_rollup:
        key = row["key"]
        if isinstance(key, tuple) and class_for(key[0]) == "attention":
            lines.append(
                f"ATTENTION_ROW kernel={key[0]} grid={key[1]} launches_per_pass={row['median_launches']} kernel_ms_per_pass={row['median_gpu_ms']} ms_per_launch={row.get('ms_per_launch')} ms_per_layer={row.get('ms_per_layer')}"
            )
    valid_coverage = [value for value in per_rep_coverage if value is not None]
    lines.append(
        f"COVERAGE ratio={coverage} per_rep_min={min(valid_coverage) if valid_coverage else None} per_rep_max={max(valid_coverage) if valid_coverage else None} band=0.85-1.0 status={result['coverage_gate']['status']}"
    )
    contamination = result["contamination"]
    lines.append(
        f"CONTAMINATION method={contamination['method']} label={contamination['label']} threshold_movement_ratio=0.03"
    )
    for row in contamination["rows"]:
        if row["contaminated"] and row["untouched_class"]:
            lines.append(
                f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']} contaminated=true"
            )
    lines.append(
        f"UNTOUCHED_KERNEL_ROWS={len(contamination['untouched_rows'])} CONTAMINATED_ROWS={sum(bool(row['contaminated']) for row in contamination['rows'])}"
    )
    lines.append(
        "SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE."
    )
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        print(line, flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
