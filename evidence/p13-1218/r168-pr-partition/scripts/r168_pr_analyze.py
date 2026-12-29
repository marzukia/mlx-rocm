#!/usr/bin/env python3
"""Analyze one PR-wheel profiled/unprofiled partition pair."""

import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
FACE = sys.argv[2]
PROFILED_RUN = sys.argv[3]
UNPROFILED_RUN = sys.argv[4]
EXPECTED_WHEEL = sys.argv[5]
EXPECTED_PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median(values):
    return statistics.median(values) if values else None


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
        for token in (
            "qmv",
            "qmm",
            "quantized",
            "matmul",
            "gemm",
            "cijk",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    ):
        return "matrix_dense"
    return "other"


def quantised_matmul(name):
    lowered = name.lower()
    return any(
        token in lowered
        for token in (
            "qmv",
            "qmm",
            "quantized",
            "matmul",
            "gemm",
            "cijk",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    )


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def grid_for(row):
    return "x".join(
        str(row.get(key, "1") or "1")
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


def summarize(rows):
    kernels = defaultdict(
        lambda: {"gpu_ms": 0.0, "launches": 0, "quantised_matmul": False}
    )
    classes = defaultdict(lambda: {"gpu_ms": 0.0, "launches": 0})
    quant_ms = 0.0
    for row in rows:
        name = row.get("Kernel_Name") or "(unnamed)"
        grid = grid_for(row)
        key = (name, grid)
        ms = duration_ms(row)
        cls = class_for(name)
        quant = quantised_matmul(name) and cls == "matrix_dense"
        kernels[key]["gpu_ms"] += ms
        kernels[key]["launches"] += 1
        kernels[key]["quantised_matmul"] = kernels[key]["quantised_matmul"] or quant
        classes[cls]["gpu_ms"] += ms
        classes[cls]["launches"] += 1
        if quant:
            quant_ms += ms
    kernel_rows = [
        {
            "kernel_name": key[0],
            "grid_shape": key[1],
            "gpu_ms": value["gpu_ms"],
            "launches": value["launches"],
            "quantised_matmul": value["quantised_matmul"],
        }
        for key, value in sorted(kernels.items())
    ]
    class_rows = [
        {"class": key, "gpu_ms": value["gpu_ms"], "launches": value["launches"]}
        for key, value in sorted(classes.items())
    ]
    return kernel_rows, class_rows, quant_ms


def rollup(per_rep, rep_field, row_field):
    keys = sorted({row[row_field] for rep in per_rep for row in rep[rep_field]})
    output = []
    for key in keys:
        values = [
            row for rep in per_rep for row in rep[rep_field] if row[row_field] == key
        ]
        output.append(
            {
                row_field: key,
                "median_gpu_ms": median([row["gpu_ms"] for row in values]),
                "median_launches": median([row["launches"] for row in values]),
            }
        )
    return output


def main():
    profile_path = ROOT / "results" / f"{PROFILED_RUN}.json"
    plain_path = ROOT / "results" / f"{UNPROFILED_RUN}.json"
    profile = json.loads(profile_path.read_text())
    plain = json.loads(plain_path.read_text())
    errors = []
    for label, payload in (("profiled", profile), ("unprofiled", plain)):
        if payload.get("wheel_so_md5") != EXPECTED_WHEEL:
            errors.append(f"{label}:WHEEL_MD5_MISMATCH")
        if (
            payload.get("prompt_tokens") != 978
            or payload.get("prompt_sha256") != EXPECTED_PROMPT_SHA
        ):
            errors.append(f"{label}:PROMPT_IDENTITY_MISMATCH")
        if payload.get("repo_head") != plain.get("repo_head"):
            errors.append(f"{label}:REPO_HEAD_MISMATCH")
        if (
            not payload.get("complete")
            or not payload.get("stream_stable")
            or not payload.get("counter_layout_valid")
        ):
            errors.append(f"{label}:ARM_VALIDITY_FAIL")
    traces = sorted((ROOT / "traces" / PROFILED_RUN).rglob("*_kernel_trace.csv"))
    if len(traces) != 1:
        errors.append(f"PROFILER_CSV_COUNT_{len(traces)}")
        traces = traces[:1]
    rows = read_trace(traces[0]) if traces else []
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
        kernel_rows, class_rows, quant_ms = summarize(selected)
        gpu_ms = sum(row["gpu_ms"] for row in kernel_rows)
        per_rep.append(
            {
                "rep": record["rep"],
                "profiled_wall_ms": record["wall_ms"],
                "unprofiled_wall_ms": plain_record["wall_ms"],
                "gpu_ms": gpu_ms,
                "matrix_quantised_matmul_ms": quant_ms,
                "coverage_ratio": (
                    gpu_ms / record["wall_ms"] if record["wall_ms"] else None
                ),
                "stream_sha": record.get("stream_sha"),
                "kernel_rows": kernel_rows,
                "class_rows": class_rows,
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
    coverage_values = [rep["coverage_ratio"] for rep in per_rep]
    if any(value is None or not 0.85 <= value <= 1.0 for value in coverage_values):
        errors.append("PER_REP_COVERAGE_OUT_OF_BAND")
    class_rollup = rollup(per_rep, "class_rows", "class") if per_rep else []
    kernel_rollup = rollup(per_rep, "kernel_rows", "kernel_name") if per_rep else []
    quant_rollup = []
    if per_rep:
        quant_rollup.append(
            {
                "class": "matrix_quantised_matmul",
                "median_gpu_ms": median(
                    [rep["matrix_quantised_matmul_ms"] for rep in per_rep]
                ),
                "median_launches": median(
                    [
                        sum(
                            row["launches"]
                            for row in rep["kernel_rows"]
                            if row["quantised_matmul"]
                        )
                        for rep in per_rep
                    ]
                ),
            }
        )
    status = "INSTRUMENT_FINDING" if errors else "PARTITION"
    result = {
        "status": status,
        "partition_published": status == "PARTITION",
        "partition_label": "SHAPE_ONLY" if errors else "BUDGET",
        "budget_published": not errors,
        "face": FACE,
        "wheel_md5": EXPECTED_WHEEL,
        "errors": errors,
        "provenance": {
            "repo_head": plain.get("repo_head"),
            "prompt_tokens": plain.get("prompt_tokens"),
            "prompt_sha256": plain.get("prompt_sha256"),
            "trace": str(traces[0]) if traces else None,
            "trace_md5": md5(traces[0]) if traces else None,
        },
        "coverage_ratio": coverage,
        "coverage_band": [0.85, 1.0],
        "per_rep": per_rep,
        "class_rollup": class_rollup,
        "matrix_quantised_matmul_rollup": quant_rollup,
        "kernel_rollup": kernel_rollup,
        "scope": {
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"STATUS: {status}",
        f"PARTITION_PUBLISHED: {str(result['partition_published']).lower()}",
        f"PARTITION_LABEL: {result['partition_label']}",
        f"BUDGET_PUBLISHED: {str(result['budget_published']).lower()}",
        f"FACE: {FACE}",
        f"WHEEL_MD5: {EXPECTED_WHEEL}",
        f"REPO_HEAD: {plain.get('repo_head')}",
        f"PROMPT_SHA256: {plain.get('prompt_sha256')}",
    ]
    for row in class_rollup + quant_rollup:
        walls = [rep["unprofiled_wall_ms"] for rep in per_rep]
        lines.append(
            f"CLASS arm=pr class={row['class']} kernel_ms_per_pass={row['median_gpu_ms']} "
            f"launches_per_pass={row['median_launches']} wall_ms_per_pass={median(walls)}"
        )
    if per_rep:
        lines.append(
            f"TOTAL arm=pr kernel_ms_per_pass={median([rep['gpu_ms'] for rep in per_rep])} "
            f"wall_ms_per_pass={median([rep['unprofiled_wall_ms'] for rep in per_rep])}"
        )
    lines.append(f"COVERAGE arm=pr ratio={coverage} band=0.85-1.0")
    lines.append(f"ERRORS: {json.dumps(errors, sort_keys=True)}")
    lines.append(
        "No percentage, build, PR, merge, decode, answer-key, or vLLM change is published."
    )
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0 if status == "PARTITION" else 2


if __name__ == "__main__":
    sys.exit(main())
