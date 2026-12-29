#!/usr/bin/env python3
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
FACE = sys.argv[2]
RUNS = {
    "control_unprofiled": sys.argv[3],
    "control_profiled": sys.argv[4],
    "candidate_unprofiled": sys.argv[5],
    "candidate_profiled": sys.argv[6],
}
EXPECTED_WHEEL = sys.argv[7]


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


def read_trace(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def rows_for_rep(rows, record):
    selected = []
    for row in rows:
        try:
            start = int(row["Start_Timestamp"])
        except (KeyError, ValueError):
            continue
        if record["start_ns"] <= start <= record["end_ns"]:
            selected.append(row)
    return selected


def summarize_rows(rows):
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


def median(values):
    return statistics.median(values) if values else None


def rollup(per_rep, key_name):
    keys = sorted({key for rep in per_rep for key in rep[key_name]}, key=str)
    output = []
    for key in keys:
        values = [
            rep[key_name].get(key, {"gpu_ms": 0.0, "launches": 0}) for rep in per_rep
        ]
        output.append(
            {
                "key": key,
                "median_gpu_ms": median([value["gpu_ms"] for value in values]),
                "median_launches": median([value["launches"] for value in values]),
            }
        )
    return output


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


def analyze_arm(profile_path, plain_path, trace_root):
    profile = json.loads(profile_path.read_text())
    plain = json.loads(plain_path.read_text())
    errors = []
    for label, payload in (("profiled", profile), ("unprofiled", plain)):
        if payload.get("wheel_so_md5") != EXPECTED_WHEEL:
            errors.append(label + ":WHEEL_MD5_MISMATCH")
        if (
            not payload.get("complete")
            or not payload.get("stream_stable")
            or not payload.get("counter_layout_valid")
        ):
            errors.append(label + ":ARM_VALIDITY_FAIL")
    traces = sorted(trace_root.rglob("*_kernel_trace.csv"))
    if len(traces) != 1:
        errors.append(f"PROFILER_CSV_COUNT_{len(traces)}")
        return {"errors": errors, "payload": profile, "plain": plain}
    rows = read_trace(traces[0])
    if not rows:
        errors.append("PROFILER_ZERO_ROWS")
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
        selected = rows_for_rep(rows, record)
        if not selected:
            errors.append(f"REP_{record['rep']}:PROFILER_ZERO_ROWS")
            continue
        kernels, classes = summarize_rows(selected)
        gpu_ms = sum(value["gpu_ms"] for value in kernels.values())
        per_rep.append(
            {
                "rep": record["rep"],
                "kernel_rows": kernels,
                "class_rows": classes,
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
    if per_rep:
        profile_total = sum(rep["profiled_wall_ms"] for rep in per_rep)
        gpu_total = sum(rep["gpu_ms"] for rep in per_rep)
        coverage = gpu_total / profile_total if profile_total else None
        if coverage is None or not 0.85 <= coverage <= 1.0:
            errors.append("COVERAGE_OUT_OF_BAND")
    class_rollup = rollup(per_rep, "class_rows") if per_rep else []
    kernel_rollup = rollup(per_rep, "kernel_rows") if per_rep else []
    return {
        "errors": errors,
        "payload": profile,
        "plain": plain,
        "trace": str(traces[0]),
        "per_rep": per_rep,
        "coverage_ratio": coverage,
        "class_rollup": class_rollup,
        "kernel_rollup": kernel_rollup,
        "identity": {
            "profiled_stream_sha": profile.get("stream_stable"),
            "unprofiled_stream_sha": plain.get("stream_stable"),
            "output_gate": profile.get("output_gate"),
        },
    }


def contamination(control, candidate):
    control_rows = {row["key"]: row for row in control.get("kernel_rollup", [])}
    candidate_rows = {row["key"]: row for row in candidate.get("kernel_rollup", [])}
    output = []
    for key in sorted(set(control_rows) | set(candidate_rows), key=str):
        name, grid = key
        left = control_rows.get(key)
        right = candidate_rows.get(key)
        control_ms = left["median_gpu_ms"] if left else None
        candidate_ms = right["median_gpu_ms"] if right else None
        ratio = (
            candidate_ms / control_ms
            if control_ms and candidate_ms is not None
            else None
        )
        movement = abs(ratio - 1) if ratio is not None else None
        cls = class_for(name)
        output.append(
            {
                "kernel_name": name,
                "class": cls,
                "grid_shape": "x".join(map(str, grid)),
                "untouched_class": cls not in ("attention", "matrix_dense"),
                "control_launches": left["median_launches"] if left else 0,
                "candidate_launches": right["median_launches"] if right else 0,
                "control_ms_per_pass": control_ms,
                "candidate_ms_per_pass": candidate_ms,
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    return output


def terminal_line_for_class(arm, row, wall):
    key = row["key"]
    return (
        f"CLASS arm={arm} class={key} kernel_ms_per_pass={row['median_gpu_ms']} "
        f"launches_per_pass={row['median_launches']} wall_ms_per_pass={wall} "
        "kernel_ms_vs_wall_ms=PROFILER_KERNEL_MS_VS_UNPROFILED_WALL_MS"
    )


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
    arms = {}
    for arm in ("control", "candidate"):
        arms[arm] = analyze_arm(
            ROOT / "results" / f"{RUNS[arm + '_profiled']}.json",
            ROOT / "results" / f"{RUNS[arm + '_unprofiled']}.json",
            ROOT / "traces" / RUNS[arm + "_profiled"],
        )
    errors = []
    for arm, result in arms.items():
        errors.extend(f"{arm}:{error}" for error in result["errors"])
    contamination_rows = []
    if not arms["control"].get("errors") and not arms["candidate"].get("errors"):
        contamination_rows = contamination(arms["control"], arms["candidate"])
    untouched = [row for row in contamination_rows if row["untouched_class"]]
    contaminated = any(row["contaminated"] for row in untouched)
    status = "INSTRUMENT_FINDING" if errors else "PARTITION"
    result = {
        "status": status,
        "partition_published": status == "PARTITION",
        "face": FACE,
        "wheel_md5": EXPECTED_WHEEL,
        "pass_definition": "identity_run_gen_tokens_1; one measured rep is one pass; cold rep excluded",
        "runs": RUNS,
        "errors": errors,
        "arms": arms,
        "contamination": {
            "label": (
                "CONTAMINATED_FOR_CLASS_PRICING"
                if contaminated
                else "CLEAN_FOR_CLASS_PRICING"
            ),
            "threshold_movement_ratio": 0.03,
            "rows": contamination_rows,
            "untouched_rows": untouched,
        },
        "scope": {"build": False, "pr": "NONE", "merge": "NONE", "vllm": "UNTOUCHED"},
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"STATUS: {status}",
        f"PARTITION_PUBLISHED: {result['partition_published']}",
        f"FACE: {FACE}",
        f"WHEEL_MD5: {EXPECTED_WHEEL}",
        f"PASS_DEFINITION: {result['pass_definition']}",
    ]
    for arm, arm_result in arms.items():
        plain = arm_result.get("plain", {})
        steady = plain.get("steady", {})
        lines.append(
            f"ARM arm={arm} complete={plain.get('complete')} stream_stable={plain.get('stream_stable')} "
            f"counter_layout_valid={plain.get('counter_layout_valid')} steady_n={steady.get('n')} "
            f"median_wall_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')}"
        )
        counters = [
            rep.get("route_counters", {}) for rep in arm_result.get("per_rep", [])
        ]
        if counters:
            lines.append(
                f"ROUTE_COUNTERS arm={arm} per_rep={json.dumps(counters, sort_keys=True)}"
            )
        for row in arm_result.get("class_rollup", []):
            wall_values = [
                rep["unprofiled_wall_ms"] for rep in arm_result.get("per_rep", [])
            ]
            lines.append(terminal_line_for_class(arm, row, median(wall_values)))
        if arm_result.get("per_rep"):
            total_kernel = median([rep["gpu_ms"] for rep in arm_result["per_rep"]])
            total_wall = median(
                [rep["unprofiled_wall_ms"] for rep in arm_result["per_rep"]]
            )
            lines.append(
                f"TOTAL arm={arm} kernel_ms_per_pass={total_kernel} wall_ms_per_pass={total_wall} "
                f"unaccounted_wall_ms_per_pass={total_wall - total_kernel if total_wall is not None and total_kernel is not None else None} "
                "kernel_ms_vs_wall_ms=PROFILER_KERNEL_MS_VS_UNPROFILED_WALL_MS"
            )
        lines.append(
            f"COVERAGE arm={arm} ratio={arm_result.get('coverage_ratio')} band=0.85-1.0"
        )
    lines.append(
        f"CONTAMINATION label={result['contamination']['label']} threshold_movement_ratio=0.03"
    )
    for row in untouched:
        lines.append(
            f"UNTOUCHED kernel={row['kernel_name']} class={row['class']} grid={row['grid_shape']} "
            f"control_launches={row['control_launches']} candidate_launches={row['candidate_launches']} "
            f"control_ms_per_pass={row['control_ms_per_pass']} candidate_ms_per_pass={row['candidate_ms_per_pass']} "
            f"duration_ratio={row['duration_ratio']} movement_ratio={row['movement_ratio']}"
        )
    lines.append(f"ERRORS: {json.dumps(errors, sort_keys=True)}")
    lines.append(
        "No percentage, build, PR, merge, decode, answer-key, or vLLM change is published."
    )
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if status == "PARTITION" else 2


if __name__ == "__main__":
    sys.exit(main())
