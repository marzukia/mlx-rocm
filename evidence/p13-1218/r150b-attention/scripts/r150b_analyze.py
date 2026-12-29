#!/usr/bin/env python3
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
FAPHASE = re.compile(
    r"^FAPHASE D=(\d+) qL=(\d+) kL=(\d+):\s*("
    + NUMBER
    + r"(?:\s+"
    + NUMBER
    + r"){9})(?:\s|$)"
)
COUNTER_KEYS = (
    "hits",
    "inserts",
    "evictions",
    "cache_peak",
    "cap",
    "effective_cap",
    "resident_entries",
    "resident_bytes",
)
STAGES = {
    "score_multiply": (1,),
    "softmax_plus_rescale": (3, 4),
    "output_multiply": (7,),
}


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


def grid_shape(row):
    return row.get("Grid_Size") or " ".join(
        row.get("Grid_Size_" + axis, "") for axis in "XYZ"
    )


def trace_rows(path):
    with path.open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def log_segments(path):
    segments = {}
    pending = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("FAPHASE "):
            pending.append(line)
        elif line.startswith("R70-REP "):
            record = json.loads(line[len("R70-REP ") :])
            segments[record["rep"]] = pending
            pending = []
    if pending:
        raise RuntimeError(f"unassigned FAPHASE records in {path}")
    return segments


def phase_vectors(lines):
    vectors = []
    incomplete = 0
    shapes = set()
    for line in lines:
        match = FAPHASE.match(line)
        if not match:
            incomplete += 1
            continue
        shapes.add(tuple(int(match.group(i)) for i in (1, 2, 3)))
        vectors.append([float(value) for value in match.group(4).split()])
    return vectors, incomplete, shapes


def phase_groups(vectors, threads):
    if not vectors or len(vectors) % threads:
        raise RuntimeError(
            f"FAPHASE count {len(vectors)} is not divisible by workgroup size {threads}"
        )
    groups = [
        vectors[index : index + threads] for index in range(0, len(vectors), threads)
    ]
    result = []
    mixed_groups = 0
    mixed_phases = set()
    for group in groups:
        if len(group) != threads:
            raise RuntimeError("short FAPHASE thread-duplicate group")
        vector = [statistics.median(row[phase] for row in group) for phase in range(10)]
        for phase in range(10):
            if len({row[phase] for row in group}) > 1:
                mixed_phases.add(phase)
        if len({tuple(row) for row in group}) > 1:
            mixed_groups += 1
        result.append(vector)
    if mixed_phases - {1, 2, 9}:
        raise RuntimeError(
            f"unexpected mixed FAPHASE phases: {sorted(mixed_phases - {1, 2, 9})}"
        )
    return result, {
        "thread_duplicate_factor": threads,
        "groups": len(groups),
        "mixed_groups": mixed_groups,
        "mixed_phases": sorted(mixed_phases),
    }


def analyze_arm(root, name, expected_md5):
    payload = json.loads((root / "results" / f"{name}.json").read_text())
    if payload.get("wheel_so_md5") != expected_md5:
        raise RuntimeError(f"wheel mismatch for {name}")
    if (
        not payload.get("valid")
        or not payload.get("complete")
        or payload.get("steady", {}).get("n") != 9
    ):
        raise RuntimeError(f"invalid or incomplete arm: {name}")
    trace_paths = sorted((root / "traces" / name).rglob("*_kernel_trace.csv"))
    if len(trace_paths) != 1:
        raise RuntimeError(f"trace count for {name}: {len(trace_paths)}")
    rows = trace_rows(trace_paths[0])
    wmma_rows = [
        row
        for row in rows
        if "kernel_sdpa_flash_wmma" in (row.get("Kernel_Name") or "")
    ]
    if not wmma_rows:
        raise RuntimeError(f"no WMMA rows for {name}")
    thread_values = {int(row["Workgroup_Size_X"]) for row in wmma_rows}
    if len(thread_values) != 1:
        raise RuntimeError(
            f"inconsistent WMMA workgroup sizes for {name}: {thread_values}"
        )
    threads = thread_values.pop()
    segments = log_segments(root / "logs" / f"{name}.log")
    if set(segments) != set(range(10)):
        raise RuntimeError(f"rep coverage mismatch for {name}: {sorted(segments)}")
    per_rep = []
    kernel_series = defaultdict(list)
    errors = []
    for record in payload["reps"]:
        if record.get("cold"):
            continue
        rep = record["rep"]
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        classes = {name: [0, 0.0] for name in ("matrix", "attention", "other")}
        kernels = {}
        wmma_count = 0
        for row in selected:
            kernel_name = row.get("Kernel_Name") or "(unnamed)"
            duration = (
                max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            )
            cls = class_for(kernel_name)
            classes[cls][0] += 1
            classes[cls][1] += duration
            if "kernel_sdpa_flash_wmma" in kernel_name:
                wmma_count += 1
            key = (kernel_name, grid_shape(row))
            if key not in kernels:
                kernels[key] = [0, 0.0]
            kernels[key][0] += 1
            kernels[key][1] += duration
        wall = float(record["wall_ms"])
        gpu_total = sum(value[1] for value in classes.values())
        coverage = gpu_total / wall if wall else None
        if coverage is None or not 0.85 <= coverage <= 1.0:
            errors.append(f"rep{rep}_coverage_out_of_band")
        vectors, incomplete, shapes = phase_vectors(segments[rep])
        if incomplete:
            errors.append(f"rep{rep}_incomplete_faphase={incomplete}")
        if shapes != {(128, 977, 977)}:
            errors.append(f"rep{rep}_unexpected_faphase_shape={sorted(shapes)}")
        groups, group_meta = phase_groups(vectors, threads)
        if len(groups) != wmma_count:
            errors.append(
                f"rep{rep}_phase_launch_mismatch={len(groups)}!= {wmma_count}"
            )
        phase_sums = [sum(vector[phase] for vector in groups) for phase in range(10)]
        attention_cycles = sum(phase_sums)
        stage_cycles = {
            stage: sum(phase_sums[phase] for phase in phases)
            for stage, phases in STAGES.items()
        }
        stage_launches = {
            stage: sum(
                1 for vector in groups if sum(vector[phase] for phase in phases) > 0
            )
            for stage, phases in STAGES.items()
        }
        for key, value in kernels.items():
            kernel_series[key].append(value)
        per_rep.append(
            {
                "rep": rep,
                "wall_ms": wall,
                "gpu_total_ms": gpu_total,
                "coverage_ratio": coverage,
                "classes": classes,
                "wmma_launch_count": wmma_count,
                "trace_attention_launch_count": classes["attention"][0],
                "phase_group_meta": group_meta,
                "phase_sums_cycles": phase_sums,
                "attention_cycles": attention_cycles,
                "stage_cycles": stage_cycles,
                "stage_launch_counts": stage_launches,
                "route_counters": {key: record.get(key) for key in COUNTER_KEYS},
                "kernel_rows": [
                    {
                        "kernel_name": key[0],
                        "grid_shape": key[1],
                        "launches": value[0],
                        "gpu_ms": value[1],
                    }
                    for key, value in sorted(kernels.items())
                ],
            }
        )
    if len(per_rep) != 9:
        errors.append(f"steady_rep_count={len(per_rep)}")
    profile_total = sum(row["wall_ms"] for row in per_rep)
    gpu_total = sum(row["gpu_total_ms"] for row in per_rep)
    coverage = gpu_total / profile_total if profile_total else None
    if coverage is None or not 0.85 <= coverage <= 1.0:
        errors.append("aggregate_coverage_out_of_band")
    class_rollup = []
    for cls in ("matrix", "attention", "other", "total"):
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
    stage_rollup = []
    for stage in STAGES:  # noqa: PLC0206
        values = [row["stage_cycles"][stage] for row in per_rep]
        launches = [row["stage_launch_counts"][stage] for row in per_rep]
        stage_rollup.append(
            {
                "stage": stage,
                "cycles_per_pass": statistics.median(values),
                "launch_count_per_pass": statistics.median(launches),
                "phase_indices": list(STAGES[stage]),
            }
        )
    attention_cycles = statistics.median(row["attention_cycles"] for row in per_rep)
    stage_map = {row["stage"]: row["cycles_per_pass"] for row in stage_rollup}
    multiplies_share = (
        (stage_map["score_multiply"] + stage_map["output_multiply"]) / attention_cycles
        if attention_cycles
        else None
    )
    softmax_share = (
        stage_map["softmax_plus_rescale"] / attention_cycles
        if attention_cycles
        else None
    )
    kernel_rollup = []
    for (kernel_name, grid), values in sorted(kernel_series.items()):
        kernel_rollup.append(
            {
                "kernel_name": kernel_name,
                "grid_shape": grid,
                "class": class_for(kernel_name),
                "median_gpu_ms": statistics.median(value[1] for value in values),
                "median_launches": statistics.median(value[0] for value in values),
            }
        )
    return {
        "name": name,
        "wheel_md5": expected_md5,
        "valid": payload["valid"],
        "complete": payload["complete"],
        "steady_n": payload["steady"]["n"],
        "trace": str(trace_paths[0]),
        "errors": errors,
        "per_rep": per_rep,
        "coverage_ratio": coverage,
        "per_rep_coverage": [row["coverage_ratio"] for row in per_rep],
        "coverage_gate": {
            "status": (
                "PASS" if not any("coverage" in error for error in errors) else "FAIL"
            ),
            "band": [0.85, 1.0],
        },
        "class_rollup": class_rollup,
        "stage_rollup": stage_rollup,
        "attention_cycles_per_pass": attention_cycles,
        "multiplies_share": multiplies_share,
        "softmax_rescale_share": softmax_share,
        "kernel_rollup": kernel_rollup,
        "route_counters_per_rep": [row["route_counters"] for row in per_rep],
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
    if len(sys.argv) != 3:
        raise SystemExit("usage: r149_analyze.py R150B_ROOT EXPECTED_WHEEL_MD5")
    root = Path(sys.argv[1]).resolve()
    expected_md5 = sys.argv[2]
    arms = {
        name: analyze_arm(root, name, expected_md5) for name in ("shipped", "candidate")
    }
    errors = [
        f"{name}:{error}" for name, arm in arms.items() for error in arm["errors"]
    ]
    rows = contamination(arms["shipped"], arms["candidate"]) if not errors else []
    contaminated = any(row["contaminated"] and row["untouched_class"] for row in rows)
    candidate = arms["candidate"]
    reads = {
        "evaluation_arm": "candidate",
        "multiplies_share": candidate["multiplies_share"],
        "softmax_rescale_share": candidate["softmax_rescale_share"],
        "read_a": {
            "threshold": 0.60,
            "met": candidate["multiplies_share"] is not None
            and candidate["multiplies_share"] >= 0.60,
            "combined_absolute_gap_ms": 46.2,
            "candidate_route": "packed-read",
        },
        "read_b": {
            "threshold": 0.35,
            "met": candidate["softmax_rescale_share"] is not None
            and candidate["softmax_rescale_share"] >= 0.35,
            "approximate_deviation_ms": 0.002,
            "approximate_speed_context_ms": 11,
            "target": "rescale staging",
        },
        "read_c": {
            "coverage_gate": candidate["coverage_gate"]["status"],
            "tool_supported": True,
            "instrument_finding": bool(errors),
            "replacement": "sampled in-model timer build",
        },
        "candidate_build_funded": False,
        "retarget_owner": "cloudy",
    }
    result = {
        "status": "PARTITION" if not errors else "INSTRUMENT_FINDING",
        "partition_published": not errors,
        "errors": errors,
        "arms": arms,
        "contamination": {
            "label": (
                "CONTAMINATED_FOR_CLASS_PRICING"
                if contaminated
                else "CLEAN_FOR_CLASS_PRICING"
            ),
            "threshold_movement_ratio": 0.03,
            "rows": rows,
            "untouched_rows": [row for row in rows if row["untouched_class"]],
        },
        "pre_registered_reads": reads,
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
    for name, arm in arms.items():
        (root / "results" / f"{name}-analysis.json").write_text(
            json.dumps(arm, indent=2, sort_keys=True) + "\n"
        )
    lines = ["# R150B attention partition terminal", ""]
    lines.append(
        f"STATUS: {result['status']}; PARTITION_PUBLISHED={str(result['partition_published']).lower()}; BUILD=false; PRODUCT_CHANGE=NONE."
    )
    lines.append(
        f"PROVENANCE wheel_md5={expected_md5} source_head=44a081276153432ed9e6d562363318114b9f998f profiler_md5=132cb6a860aa84f0457251da97f6aa73 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
    )
    for name in ("shipped", "candidate"):
        arm = arms[name]
        lines.append(
            f"ARM {name}: valid={str(arm['valid']).lower()} complete={str(arm['complete']).lower()} steady_n={arm['steady_n']} wheel_md5={arm['wheel_md5']}"
        )
        for row in arm["class_rollup"]:
            lines.append(
                f"TRACE_CLASS arm={name} class={row['class']} kernel_ms_per_pass={row['kernel_ms_per_pass']} launches_per_pass={row['launches_per_pass']} wall_ms_per_pass={row['wall_ms_per_pass']}"
            )
        for row in arm["stage_rollup"]:
            lines.append(
                f"PHASE arm={name} stage={row['stage']} cycles_per_pass={row['cycles_per_pass']} launch_count_per_pass={row['launch_count_per_pass']} phase_indices={row['phase_indices']}"
            )
        lines.append(
            f"COVERAGE arm={name} ratio={arm['coverage_ratio']} per_rep_min={min(arm['per_rep_coverage'])} per_rep_max={max(arm['per_rep_coverage'])} band=0.85-1.0 status={arm['coverage_gate']['status']}"
        )
        for rep, counters in enumerate(arm["route_counters_per_rep"], 1):
            lines.append(
                f"ROUTE_COUNTERS arm={name} rep={rep} "
                + json.dumps(counters, sort_keys=True)
            )
        for row in arm["per_rep"]:
            lines.append(
                f"PHASE_QUALITY arm={name} rep={row['rep']} groups={row['phase_group_meta']['groups']} mixed_groups={row['phase_group_meta']['mixed_groups']} mixed_phases={row['phase_group_meta']['mixed_phases']} wmma_launches={row['wmma_launch_count']}"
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
    lines.append("PRE_REGISTERED_READ " + json.dumps(reads, sort_keys=True))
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
