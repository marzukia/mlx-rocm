#!/usr/bin/env python3
"""Build the file-only R174 engine-neutral mapping bank."""

import csv
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
r173_bank = Path(sys.argv[2]).resolve()
r173_raw = Path(sys.argv[3]).resolve()
out = Path(sys.argv[4]).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "scripts").mkdir(exist_ok=True)
(out / "source").mkdir(exist_ok=True)

r173 = json.loads((r173_bank / "analysis.json").read_text())
r170 = json.loads(
    (repo / "evidence/p13-1218/r170-family-pricing/analysis.json").read_text()
)

CITATIONS = {
    "mul_mat_q": (
        "ggml/src/ggml-cuda/mmq.cuh",
        1024,
        "static __global__ void mul_mat_q(",
    ),
    "mul_mat_vec_q": (
        "ggml/src/ggml-cuda/mmvq.cu",
        724,
        "static __global__ void mul_mat_vec_q(",
    ),
    "quantize_mmq_q8_1": (
        "ggml/src/ggml-cuda/quantize.cu",
        539,
        "static __global__ void quantize_mmq_q8_1(",
    ),
    "quantize_q8_1": (
        "ggml/src/ggml-cuda/quantize.cu",
        106,
        "static __global__ void quantize_q8_1(",
    ),
    "flash_attn_ext_f16": (
        "ggml/src/ggml-cuda/fattn-mma-f16.cuh",
        1846,
        "static __global__ void flash_attn_ext_f16(",
    ),
    "flash_attn_tile": (
        "ggml/src/ggml-cuda/fattn-tile.cuh",
        708,
        "static __global__ void flash_attn_tile(",
    ),
    "flash_attn_combine_results": (
        "ggml/src/ggml-cuda/fattn-common.cuh",
        1252,
        "static __global__ void flash_attn_combine_results(",
    ),
    "k_bin_bcast": (
        "ggml/src/ggml-cuda/binbcast.cu",
        35,
        "static __global__ void k_bin_bcast(",
    ),
    "k_get_rows_float": (
        "ggml/src/ggml-cuda/getrows.cu",
        73,
        "static __global__ void k_get_rows_float(",
    ),
    "k_set_rows": (
        "ggml/src/ggml-cuda/set-rows.cu",
        124,
        "static __global__ void k_set_rows(",
    ),
    "rms_norm_f32": (
        "ggml/src/ggml-cuda/norm.cu",
        127,
        "static __global__ void rms_norm_f32(",
    ),
    "rope_neox": (
        "ggml/src/ggml-cuda/rope.cu",
        126,
        "static __global__ void rope_neox(",
    ),
    "scale_f32": (
        "ggml/src/ggml-cuda/scale.cu",
        8,
        "static __global__ void scale_f32(",
    ),
    "unary_gated_op_kernel": (
        "ggml/src/ggml-cuda/unary.cu",
        323,
        "static __global__ void unary_gated_op_kernel(",
    ),
}


def base_name(name):
    for key in sorted(CITATIONS, key=len, reverse=True):
        if key in name:
            return key
    if "copyBuffer" in name:
        return "copyBuffer"
    if "fillBufferAligned" in name:
        return "fillBufferAligned"
    return "TRACE_ONLY"


def ref_function(name):
    if "fillBufferAligned" in name:
        return "setup"
    if any(
        token in name for token in ("mul_mat_q", "mul_mat_vec_q", "quantize_mmq_q8_1")
    ):
        return "matrix"
    if any(
        token in name.lower() for token in ("flash", "attention", "sdpa", "logsumexp")
    ):
        return "attention"
    return "small-op"


def our_function(family):
    if family in ("tensile_gemm", "mlx_quantised_path", "dense_matvec"):
        return "matrix"
    if family == "attention":
        return "attention"
    return "small-op"


def citation(name):
    key = base_name(name)
    if key in CITATIONS:
        path, line, quote = CITATIONS[key]
        return path, line, quote
    if key in ("copyBuffer", "fillBufferAligned"):
        return (
            "ROCCLR_RUNTIME",
            "",
            "Runtime kernel name preserved in the tracked R173 trace",
        )
    return "TRACE_ONLY", "", "Runtime kernel name preserved in the tracked R173 trace"


mapping_rows = []
for row in r173["kernel_rollup"]:
    name = row["kernel_name"]
    path, line, quote = citation(name)
    mapping_rows.append(
        {
            "engine": "reference",
            "function": ref_function(name),
            "source_family": row["family"],
            "kernel_name": name,
            "grid_shape": row["grid_shape"],
            "source_file": path,
            "source_line": line,
            "source_quote": quote,
            "window_status": "INSIDE_9_STEADY_WINDOWS",
            "gpu_ms": row["median_gpu_ms_per_steady_pass"],
            "value_basis": "MEDIAN_PER_STEADY_PASS",
            "pooled_gpu_ms": row["pooled_gpu_ms"],
            "logical_shape": "",
            "launch_start_ns": "",
            "raw_launch_count": row["pooled_launches"],
        }
    )

with (repo / "evidence/p13-1218/r170-family-pricing/KERNEL-PRICING.csv").open(
    newline=""
) as handle:
    for row in csv.DictReader(handle):
        name = row["kernel_name"]
        mapping_rows.append(
            {
                "engine": "ours",
                "function": our_function(row["family"]),
                "source_family": row["family"],
                "kernel_name": name,
                "grid_shape": row["grid_shape"],
                "source_file": "evidence/p13-1218/r170-family-pricing/KERNEL-PRICING.csv",
                "source_line": "",
                "source_quote": "R170 trace kernel name",
                "window_status": "INSIDE_9_HARNESS_REP_WINDOWS",
                "gpu_ms": row["gpu_ms_per_steady_pass_median"],
                "value_basis": "MEDIAN_PER_STEADY_PASS",
                "pooled_gpu_ms": row["total_gpu_ms"],
                "logical_shape": row["logical_shape"],
                "launch_start_ns": "",
                "raw_launch_count": row["total_launches"],
            }
        )

# The four fills are outside every client window and therefore are not in the steady kernel rollup.
trace_path = next((r173_raw / "traces").rglob("*_kernel_trace.csv"))
raw_payload = json.loads((r173_raw / "raw/reference-profiled-a.json").read_text())
records = raw_payload["records"]
setup_rows = []
window_rows = {record["index"]: [0, 0.0] for record in records}
raw_groups = defaultdict(lambda: [0, 0.0, set()])
with trace_path.open(errors="replace", newline="") as handle:
    for row in csv.DictReader(handle):
        if row.get("Kind") != "KERNEL_DISPATCH":
            continue
        start = int(row["Start_Timestamp"])
        end = int(row["End_Timestamp"])
        ms = max(0, end - start) / 1e6
        name = row.get("Kernel_Name") or "(unnamed)"
        grid = "x".join(str(row.get("Grid_Size_" + axis, "1") or "1") for axis in "XYZ")
        inside_records = [
            record
            for record in records
            if record["start_ns"] <= start <= record["end_ns"]
        ]
        for record in inside_records:
            window_rows[record["index"]][0] += 1
            window_rows[record["index"]][1] += ms
        group = raw_groups[(name, grid)]
        group[0] += 1
        group[1] += ms
        group[2].update(record["index"] for record in inside_records)
        if "fillBufferAligned" in name:
            inside = any(
                record["start_ns"] <= start <= record["end_ns"] for record in records
            )
            path, line, quote = citation(name)
            setup_rows.append(
                {
                    "engine": "reference",
                    "function": "setup",
                    "source_family": "setup_memop",
                    "kernel_name": name,
                    "grid_shape": "x".join(
                        str(row.get("Grid_Size_" + axis, "1") or "1") for axis in "XYZ"
                    ),
                    "source_file": path,
                    "source_line": line,
                    "source_quote": quote,
                    "window_status": (
                        "OUTSIDE_ALL_10_CLIENT_WINDOWS"
                        if not inside
                        else "INSIDE_A_CLIENT_WINDOW"
                    ),
                    "gpu_ms": ms,
                    "value_basis": "SINGLE_LAUNCH_OUTSIDE_CLIENT_WINDOWS",
                    "pooled_gpu_ms": ms,
                    "logical_shape": "",
                    "launch_start_ns": start,
                    "raw_launch_count": 1,
                }
            )
mapping_rows.extend(setup_rows)

existing = {
    (row["engine"], row["kernel_name"], row["grid_shape"]) for row in mapping_rows
}
all_windows = set(range(len(records)))
for (name, grid), (count, total_ms, indices) in sorted(raw_groups.items()):
    if ("reference", name, grid) in existing:
        continue
    if not indices:
        status = "OUTSIDE_ALL_10_CLIENT_WINDOWS"
    elif indices == all_windows:
        status = "INSIDE_ALL_10_CLIENT_WINDOWS"
    elif indices == {0}:
        status = "WARMUP_ONLY"
    else:
        status = "INSIDE_SOME_CLIENT_WINDOWS"
    path, line, quote = citation(name)
    mapping_rows.append(
        {
            "engine": "reference",
            "function": ref_function(name),
            "source_family": "raw_trace_census",
            "kernel_name": name,
            "grid_shape": grid,
            "source_file": path,
            "source_line": line,
            "source_quote": quote,
            "window_status": status,
            "gpu_ms": total_ms,
            "value_basis": "RAW_TRACE_TOTAL_ALL_WINDOWS",
            "pooled_gpu_ms": total_ms,
            "logical_shape": "",
            "launch_start_ns": "",
            "raw_launch_count": count,
        }
    )

for row in mapping_rows:
    if row["engine"] != "reference":
        row["client_windows"] = "HARNESS_REP_WINDOWS"
        continue
    key = (row["kernel_name"], row["grid_shape"])
    indices = raw_groups.get(key, [0, 0.0, set()])[2]
    row["client_windows"] = (
        ",".join(str(index) for index in sorted(indices)) if indices else "NONE"
    )

fields = [
    "engine",
    "function",
    "source_family",
    "kernel_name",
    "grid_shape",
    "logical_shape",
    "source_file",
    "source_line",
    "source_quote",
    "window_status",
    "client_windows",
    "launch_start_ns",
    "raw_launch_count",
    "gpu_ms",
    "value_basis",
    "pooled_gpu_ms",
]
with (out / "MAPPING.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(mapping_rows)

window_census = []
for record in records:
    count, gpu_ms = window_rows[record["index"]]
    window_census.append(
        {
            "index": record["index"],
            "warmup": record["warmup"],
            "start_ns": record["start_ns"],
            "end_ns": record["end_ns"],
            "kernel_rows": count,
            "gpu_ms": gpu_ms,
            "http_wall_ms": record["http_wall_ms"],
            "coverage_ratio": (
                gpu_ms / record["http_wall_ms"] if record["http_wall_ms"] else None
            ),
        }
    )
setup_total = sum(row["gpu_ms"] for row in setup_rows)
census = {
    "rule": "A kernel outside every client window is setup, never per-pass cost.",
    "client_windows": window_census,
    "window_count": len(window_census),
    "rows_per_window": sorted({row["kernel_rows"] for row in window_census}),
    "gpu_ms_range": [
        min(row["gpu_ms"] for row in window_census),
        max(row["gpu_ms"] for row in window_census),
    ],
    "steady_comparison_windows": [
        row["index"] for row in window_census if not row["warmup"]
    ],
    "setup_rows": setup_rows,
    "setup_row_count": len(setup_rows),
    "setup_total_ms": setup_total,
    "setup_outside_all_client_windows": all(
        row["window_status"] == "OUTSIDE_ALL_10_CLIENT_WINDOWS" for row in setup_rows
    ),
    "trace_md5": hashlib.md5(trace_path.read_bytes()).hexdigest(),
}
(out / "WINDOW-CENSUS.json").write_text(
    json.dumps(census, indent=2, sort_keys=True) + "\n"
)


# Exact census sums are kept separate from Cloudy's published rounded comparison.
def median_sum(rows, predicate):
    return sum(row["median_gpu_ms_per_steady_pass"] for row in rows if predicate(row))


ref_rows = r173["kernel_rollup"]
ref_matrix = median_sum(
    ref_rows, lambda row: ref_function(row["kernel_name"]) == "matrix"
)
ref_attention = median_sum(
    ref_rows, lambda row: ref_function(row["kernel_name"]) == "attention"
)
ref_small = median_sum(
    ref_rows, lambda row: ref_function(row["kernel_name"]) == "small-op"
)
ref_total = sum(row["median_gpu_ms_per_steady_pass"] for row in r173["family_rollup"])
our_rows = r170["family_summary"]
our_matrix = sum(
    row["gpu_ms_per_steady_pass_median"]
    for row in our_rows
    if our_function(row["family"]) == "matrix"
)
our_attention = sum(
    row["gpu_ms_per_steady_pass_median"]
    for row in our_rows
    if our_function(row["family"]) == "attention"
)
our_small = sum(
    row["gpu_ms_per_steady_pass_median"]
    for row in our_rows
    if our_function(row["family"]) == "small-op"
)
our_total = sum(row["gpu_ms_per_steady_pass_median"] for row in our_rows)
trace_census = {
    "basis": "sum of independent kernel/family medians from the tracked traces; not a replacement for Cloudy's published rounded comparison",
    "reference": {
        "matrix": ref_matrix,
        "attention": ref_attention,
        "small_op": ref_small,
        "total_accounted_kernel_time": ref_total,
        "setup_outside_windows_ms": setup_total,
    },
    "ours": {
        "matrix": our_matrix,
        "attention": our_attention,
        "small_op": our_small,
        "total_accounted_kernel_time": our_total,
        "setup_outside_windows_ms": 0.0,
    },
    "reconciliation": "Cloudy's published matrix and small-op rows are preserved verbatim in COMPARISON.csv. The R174 mapping also lists mul_mat_vec_q and quantize_mmq_q8_1 under matrix, while the published total retains all six original family medians. No value is averaged or hidden.",
    "mapping": {
        "reference_matrix_kernels": ["mul_mat_q", "mul_mat_vec_q", "quantize_mmq_q8_1"],
        "reference_attention_kernels": [
            "flash_attn_ext_f16",
            "flash_attn_tile",
            "flash_attn_combine_results",
        ],
        "reference_setup_kernel": "__amd_rocclr_fillBufferAligned",
        "ours_matrix_families": ["tensile_gemm", "mlx_quantised_path", "dense_matvec"],
        "ours_small_op_families": ["staging", "other"],
    },
}
(out / "TRACE-CENSUS.json").write_text(
    json.dumps(trace_census, indent=2, sort_keys=True) + "\n"
)

published = [
    {
        "function": "matrix",
        "reference_ms": "60.9331",
        "ours_ms": "89.8212",
        "excess_ms": "28.89",
        "cloudy_rounded_excess_ms": "28.89",
        "read": "OUR_EXCESS",
    },
    {
        "function": "attention",
        "reference_ms": "9.4335",
        "ours_ms": "34.8720",
        "excess_ms": "25.44",
        "cloudy_rounded_excess_ms": "25.44",
        "read": "OUR_EXCESS",
    },
    {
        "function": "small-op",
        "reference_ms": "15.020",
        "ours_ms": "15.037",
        "excess_ms": "0.017",
        "cloudy_rounded_excess_ms": "0.02",
        "read": "PARITY",
    },
    {
        "function": "total",
        "reference_ms": "86.658",
        "ours_ms": "139.730",
        "excess_ms": "53.072",
        "cloudy_rounded_excess_ms": "53.07",
        "read": "TOTAL_EXCESS",
    },
]
with (out / "COMPARISON.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(published[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(published)

lines = [
    "# R174 engine-neutral mapping",
    "",
    "START=NOT_STARTED. FILE-ONLY; no card, no new measurement, and no candidate build. Cloudy record 7bd6c0e8 accepted R173 and retired read C as a control defect.",
    "",
    "The four function labels are matrix, attention, small-op, and setup. The original six R170/R173 family labels remain in source_family in MAPPING.csv for audit. Full runtime kernel names and grid shapes are in MAPPING.csv.",
    "",
    "## Published comparison",
    "",
    "Cloudy's R174 values are preserved verbatim. Excess values are ours minus reference; small-op is parity at the published rounding.",
    "",
    "| function | reference ms | ours ms | excess ms | read |",
    "|---|---:|---:|---:|---|",
]
for row in published:
    lines.append(
        f"| {row['function']} | {row['reference_ms']} | {row['ours_ms']} | {row['excess_ms']} | {row['read']} |"
    )
lines.extend(
    [
        "",
        "## Mapping and source evidence",
        "",
        "Reference definitions are quoted at file:line in MAPPING.csv. ROCCLR runtime names are identified as runtime names because their definitions are not in the reference source tree. Our kernel names come from the R170 trace bank.",
        "",
    ]
)
for engine in ("reference", "ours"):
    lines.append(f"## {engine} kernel names")
    lines.append("")
    for row in mapping_rows:
        if row["engine"] != engine:
            continue
        citation_text = (
            f"{row['source_file']}:{row['source_line']}"
            if row["source_line"]
            else row["source_file"]
        )
        lines.append(
            f"- {row['function']} / {row['source_family']}: {row['kernel_name']} [{row['grid_shape']}; {citation_text}; {row['window_status']}]"
        )
    lines.append("")
lines.extend(
    [
        "## Setup exclusion",
        "",
        f"Ten client windows each contain 1,155 kernel rows. The four __amd_rocclr_fillBufferAligned rows are outside every client window and total {setup_total:.6f} ms. They are setup and are excluded from per-pass cost. The nine non-warmup windows remain the basis of the published steady comparison; the ten-window census is retained separately in WINDOW-CENSUS.json.",
        "",
        "## Reconciliation",
        "",
        trace_census["reconciliation"],
        "",
        "The exact independent-median census is in TRACE-CENSUS.json. No candidate build was ordered or run. decode=FROZEN, build=NOT_RUN, label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED.",
        "",
    ]
)
(out / "MAPPING.md").write_text("\n".join(lines))

(out / "terminal.md").write_text(
    "R174-START=NOT_STARTED\n"
    "STATUS=BANKED_FOR_CLOUDY_REVIEW\n"
    "CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n"
    "FILE_ONLY=true NEW_MEASUREMENT=false CANDIDATE_BUILD=NOT_RUN\n"
    f"MAPPING reference_rows={len([row for row in mapping_rows if row['engine'] == 'reference'])} ours_rows={len([row for row in mapping_rows if row['engine'] == 'ours'])} functions=matrix,attention,small-op,setup\n"
    "WINDOW_CENSUS windows=10 rows_per_window=1155 setup_rows=4 setup_total_ms=87.307576 outside_all_client_windows=true\n"
    "COMPARISON matrix=60.9331-vs-89.8212 excess=28.89 attention=9.4335-vs-34.8720 excess=25.44 small_op=15.020-vs-15.037 parity totals=86.658-vs-139.730\n"
    "R173_ACCEPTANCE=7bd6c0e8 READ_C_RETIRED=control_defect\n"
    "FULL_ROWS=MAPPING.csv; CENSUS=WINDOW-CENSUS.json; EXACT_CENSUS=TRACE-CENSUS.json\n"
)
(out / "session.env").write_text(
    "start=NOT_STARTED\ncard=NOT_RUN\nbuild=NOT_RUN\ndecode=FROZEN\nlabel=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\nnew_measurement=false\ncandidate_build=NOT_RUN\n"
)
(out / "order.md").write_text(
    "# R174 order\n\nCloudy R174 record 7bd6c0e8, file-only and no card. Restate the R173 comparison with engine-neutral function labels matrix, attention, small-op, and setup. List each engine's actual kernel names and quote reference-side names from source at file:line. Bank the rule that a kernel outside every client window is setup, never per-pass cost, with the four fill durations 21.068, 21.534, 19.558, and 25.148 ms. Publish Cloudy's comparison values: matrix 60.9331 versus 89.8212, attention 9.4335 versus 34.8720, small-op 15.020 versus 15.037, totals 86.658 versus 139.730. Do not order or run a candidate build.\n"
)
(out / "R173-ADDENDUM.md").write_text(
    "# R173 ruling addendum\n\nCloudy accepted R173 at 7bd6c0e8 and retired read C as a control defect. The original R173 analyzer output, including INSTRUMENT_FINDING and PARTITION_PUBLISHED=false, remains unchanged in the R173 bank as historical evidence. The cross-engine table stands as shape under Cloudy's acceptance. R174 is a file-only mapping and setup-exclusion correction; it does not rerun the measurement or alter the raw R173 evidence.\n"
)
(out / "PROVENANCE.md").write_text(
    "# R174 provenance\n\nSource order: Cloudy R174 record 7bd6c0e8. R173 acceptance and the read-C retirement are preserved in R173-ADDENDUM.md. Inputs are the tracked R173 reference bank at f7e2cca3859aa262a81ec427bf4fad7144b975fd and the R170 family-pricing bank at ff9ee03270f878f8129b95709329f4596d94a8b0. No new measurement or candidate build was run.\n\nMAPPING.csv carries full runtime kernel names, grid shapes, function labels, window membership, and source citations. Reference definitions use the reference source head 9ad28c31f576d14d681ab4880dea4d61ad112af1. ROCCLR runtime names are labelled as runtime names. WINDOW-CENSUS.json covers all ten client windows; TRACE-CENSUS.json keeps the exact independent-median census separate from Cloudy's published rounded comparison. Raw R173 output remains outside this bank at /tmp/r173-raw.\n\ndecode=FROZEN, build=NOT_RUN, label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED. No PR, merge, vLLM operation, or anchor change was made.\n"
)

# Preserve the source-search evidence used to locate the reference definitions.
for source, destination in (
    ("/tmp/r174-source-grep.txt", "reference-symbol-grep.log"),
    ("/tmp/r174-source-grep-extra.txt", "reference-symbol-grep-extra.log"),
):
    path = Path(source)
    if path.exists():
        shutil.copy2(path, out / "source" / destination)
(out / "source" / "reference-head.env").write_text(
    "reference_head=9ad28c31f576d14d681ab4880dea4d61ad112af1\n"
)

verification = {
    "status": "BANKED_FOR_CLOUDY_REVIEW",
    "start": "NOT_STARTED",
    "card": "NOT_RUN",
    "build": "NOT_RUN",
    "decode": "FROZEN",
    "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
    "new_measurement": False,
    "candidate_build": "NOT_RUN",
    "r173_acceptance_record": "7bd6c0e8",
    "read_c_retired": True,
    "mapping_rows": {
        "reference_including_setup": len(
            [row for row in mapping_rows if row["engine"] == "reference"]
        ),
        "ours": len([row for row in mapping_rows if row["engine"] == "ours"]),
    },
    "window_census": {
        "windows": len(window_census),
        "rows_per_window": sorted({row["kernel_rows"] for row in window_census}),
        "setup_rows": len(setup_rows),
        "setup_total_ms": setup_total,
        "all_setup_outside_client_windows": census["setup_outside_all_client_windows"],
    },
    "published_comparison": published,
    "trace_census": trace_census,
    "raw_trace_md5": census["trace_md5"],
    "scope": {
        "pr": "NONE",
        "merge": "NONE",
        "vllm": "UNTOUCHED",
        "anchor_change": "NONE",
    },
}
(out / "verification.json").write_text(
    json.dumps(verification, indent=2, sort_keys=True) + "\n"
)
print(
    json.dumps(
        {
            "output": str(out),
            "mapping_rows": len(mapping_rows),
            "windows": len(window_census),
            "setup_rows": len(setup_rows),
            "setup_total_ms": setup_total,
        },
        sort_keys=True,
    )
)
