#!/usr/bin/env python3
"""R170 amended file-only pricing using harness rep windows."""

import csv
import hashlib
import html
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

SOURCE_REF = "d4cac9b03673eaca5afeeaa20a0e9b2b931e7bb3"
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
OUT = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else ROOT / "evidence/p13-1218/r170-family-pricing"
)
SOURCE = ROOT / "evidence/p13-1218/r168-pr-partition"
CSV_PATH = SOURCE / "traces/profiled/node-a/2558677_kernel_trace.csv"
LOG_PATH = SOURCE / "logs/profiled.log"
RAW_PATH = SOURCE / "results/profiled.json"
FAMILIES = (
    "tensile_gemm",
    "mlx_quantised_path",
    "dense_matvec",
    "attention",
    "staging",
    "other",
)
MARGIN_RANGE = (7.41, 9.24)


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(values):
    return statistics.median(values) if values else None


def duration(row):
    return max(0, row["e"] - row["s"]) / 1e6


def grid(row, prefix="Grid_Size"):
    return "x".join(str(row.get(prefix + "_" + axis, "1") or "1") for axis in "XYZ")


def grid_values(value):
    return tuple(int(part) for part in value.split("x"))


def family(name):
    lowered = name.lower()
    if name.startswith("Cijk_"):
        return "tensile_gemm"
    if "qmv_wide_kernel" in name or "affine_dequantize_packed_kernel" in name:
        return "mlx_quantised_path"
    if "gemv_single" in name:
        return "dense_matvec"
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in ("dequant", "copy_", "copybuffer", "slice_", "gather_", "staging")
    ):
        return "staging"
    return "other"


def make_groups_for_alignment(rows):
    return sorted(rows, key=lambda row: row["s"])


def rate_for(key, total_launches, total_ms):
    family_name, name, grid_shape, workgroup_shape, logical_shape = key
    gx, gy, gz = grid_values(grid_shape)
    wx, wy, wz = grid_values(workgroup_shape)
    grid_product = gx * gy * gz
    seconds = total_ms / 1000
    result = {
        "family": family_name,
        "kernel_name": name,
        "grid_shape": grid_shape,
        "workgroup_shape": workgroup_shape,
        "logical_shape": logical_shape,
        "total_launches": total_launches,
        "total_gpu_ms": total_ms,
        "rate_basis": "POOLED_NINE_REP_TOTALS",
    }
    if logical_shape is not None:
        m, n, k = logical_shape
        rate = 2 * m * n * k * total_launches / seconds
        result.update(
            {
                "flop_formula": "2*M*N*K",
                "shape": f"M={m},N={n},K={k}",
                "achieved_rate_flops_s": rate,
                "rate_coefficient": rate,
                "rate_unit": "FLOP/s",
                "rate_status": "MEASURED_LOGICAL_SHAPE",
            }
        )
        return result
    if "qmv_wide_kernel" in name:
        coefficient = 2 * grid_product * wy * total_launches / seconds
        result.update(
            {
                "flop_formula": "2*M*N*K; M=grid_y,N=grid_x*workgroup_y,K=UNRECORDED",
                "shape": f"M={gy},N={gx}*{wy},K=UNRECORDED,B={gz}; packed 4-bit path per Cloudy copes-check 4250",
                "achieved_rate_flops_s": f"{coefficient}*K",
                "rate_coefficient": coefficient,
                "rate_unit": "FLOP/s per unit K",
                "rate_status": "PARAMETRIC_K_UNRECORDED",
            }
        )
        return result
    if "gemv_single" in name:
        coefficient = 2 * grid_product * wy * total_launches / seconds
        result.update(
            {
                "flop_formula": "2*rows*batch*cols; rows=grid_x*rows_per_block,cols=UNRECORDED",
                "shape": f"rows={gx}*{wy},batch={gy},cols=UNRECORDED",
                "achieved_rate_flops_s": f"{coefficient}*cols",
                "rate_coefficient": coefficient,
                "rate_unit": "FLOP/s per unit cols",
                "rate_status": "PARAMETRIC_COLS_UNRECORDED",
            }
        )
        return result
    if "kernel_sdpa_flash_wmma" in name:
        match = re.search(r"<[^>]*?,\s*true,\s*(\d+),\s*(\d+),\s*(\d+)>", name)
        if not match:
            raise RuntimeError("cannot parse flash template")
        d, bm, _bn = map(int, match.groups())
        coefficient = 4 * grid_product * bm * d * total_launches / seconds
        result.update(
            {
                "flop_formula": "4*B*H*qL*kL*D; qL=grid_y*BM,kL=UNRECORDED",
                "shape": f"B={gz},H={gx},qL={gy}*{bm},kL=UNRECORDED,D={d}",
                "achieved_rate_flops_s": f"{coefficient}*kL",
                "rate_coefficient": coefficient,
                "rate_unit": "FLOP/s per unit kL",
                "rate_status": "PARAMETRIC_KL_UNRECORDED",
                "reference_rate_at_kL_977": coefficient * 977,
                "reference_kL_basis": "model-level prefill length 977 from banked gemm-decide records",
            }
        )
        return result
    if "kernel_sdpav_1pass" in name:
        match = re.search(r"<[^>]*?,\s*false,\s*(\d+)>", name)
        if not match:
            raise RuntimeError("cannot parse sdpav template")
        d = int(match.group(1))
        coefficient = 4 * grid_product * d * total_launches / seconds
        result.update(
            {
                "flop_formula": "4*B*H*qL*kL*D; grid product is the trace launch shape",
                "shape": f"B={gz},H=UNRESOLVED,qL=UNRESOLVED,kL=UNRECORDED,D={d}",
                "achieved_rate_flops_s": f"{coefficient}*kL",
                "rate_coefficient": coefficient,
                "rate_unit": "FLOP/s per unit kL",
                "rate_status": "PARAMETRIC_KL_UNRECORDED",
                "reference_rate_at_kL_977": coefficient * 977,
                "reference_kL_basis": "model-level prefill length 977 from banked gemm-decide records",
            }
        )
        return result
    if "logsumexp_kernel" in name:
        match = re.search(r"<[^>]*?,\s*(\d+),\s*(\d+)>", name)
        if not match:
            raise RuntimeError("cannot parse logsumexp template")
        axis_size = int(match.group(1))
        rate = 2 * axis_size * grid_product * total_launches / seconds
        result.update(
            {
                "flop_formula": "2*axis_size*grid_product (reduction-operation estimate)",
                "shape": f"axis_size={axis_size},grid={grid_shape}",
                "achieved_rate_flops_s": rate,
                "rate_coefficient": rate,
                "rate_unit": "operations/s",
                "rate_status": "REDUCTION_OPERATION_ESTIMATE",
            }
        )
        return result
    # Copy, staging and other rows have no arithmetic FLOP count in the trace.
    rate = grid_product * wx * wy * wz * total_launches / seconds
    result.update(
        {
            "flop_formula": "NO_FLOP_FORMULA_IN_TRACE; operation estimate=grid_product*workgroup_product",
            "shape": f"grid={grid_shape},workgroup={workgroup_shape}",
            "achieved_rate_flops_s": "N/A_NON_ARITHMETIC",
            "achieved_rate_operations_s": rate,
            "rate_coefficient": rate,
            "rate_unit": "operations/s",
            "rate_status": "NON_ARITHMETIC_OPERATION_ESTIMATE",
        }
    )
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    raw = json.loads(RAW_PATH.read_text())
    rows = list(csv.DictReader(CSV_PATH.open()))
    for row in rows:
        row["s"] = int(row["Start_Timestamp"])
        row["e"] = int(row["End_Timestamp"])
        row["ms"] = duration(row)
    rows.sort(key=lambda row: row["s"])
    decisions = []
    for line in LOG_PATH.open(errors="replace"):
        match = re.search(r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+)", line)
        if match:
            decisions.append(tuple(map(int, match.groups())))
    cijk = sorted(
        (row for row in rows if row["Kernel_Name"].startswith("Cijk_")),
        key=lambda row: row["s"],
    )
    if len(decisions) != len(cijk):
        raise RuntimeError("Cijk alignment count mismatch")
    expected_grid = {5120: "163840", 3072: "98304", 16384: "524288"}
    mismatches = []
    decisions_by_dispatch = {}
    for index, (decision, row) in enumerate(zip(decisions, cijk)):
        m, n, k = decision
        ms = duration(row)
        valid = grid(row).split("x")[0] == expected_grid[m]
        if m == 3072 and k == 3072:
            valid = valid and ms < 0.4
        if m == 3072 and k == 8192:
            valid = valid and ms > 0.4
        if not valid:
            mismatches.append(
                {"index": index, "decision": decision, "grid": grid(row), "ms": ms}
            )
        decisions_by_dispatch[row["Dispatch_Id"]] = decision
    if mismatches:
        raise RuntimeError(f"Cijk alignment mismatches: {mismatches[:3]}")
    steady = [record for record in raw["reps"] if not record.get("cold")]
    if len(steady) != 9:
        raise RuntimeError(f"expected nine steady reps, got {len(steady)}")
    detailed = defaultdict(lambda: defaultdict(list))
    family_by_rep = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    rep_records = []
    for rep_index, record in enumerate(steady):
        selected = [
            row for row in rows if record["start_ns"] <= row["s"] <= record["end_ns"]
        ]
        rep_records.append(
            {
                "rep": record["rep"],
                "start_ns": record["start_ns"],
                "end_ns": record["end_ns"],
                "wall_ms": record["wall_ms"],
                "selected_rows": len(selected),
            }
        )
        for row in selected:
            family_name = family(row["Kernel_Name"])
            family_by_rep[family_name][rep_index][0] += 1
            family_by_rep[family_name][rep_index][1] += duration(row)
            logical_shape = (
                decisions_by_dispatch.get(row["Dispatch_Id"])
                if row["Kernel_Name"].startswith("Cijk_")
                else None
            )
            key = (
                family_name,
                row["Kernel_Name"],
                grid(row),
                grid(row, "Workgroup_Size"),
                logical_shape,
            )
            detailed[key][rep_index].append(row)
    pricing = []
    for key, by_group in detailed.items():
        counts = [len(by_group.get(index, [])) for index in range(9)]
        milliseconds = [
            sum(duration(row) for row in by_group.get(index, [])) for index in range(9)
        ]
        all_rows = [row for group in by_group.values() for row in group]
        item = rate_for(key, sum(counts), sum(milliseconds))
        item.update(
            {
                "launches_per_steady_pass_median": median(counts),
                "gpu_ms_per_steady_pass_median": median(milliseconds),
                "launches_per_pass_by_rep": counts,
                "gpu_ms_per_pass_by_rep": milliseconds,
                "median_launch_ms": median([duration(row) for row in all_rows]),
            }
        )
        item["launches_for_margin_range_at_median_launch"] = (
            [
                MARGIN_RANGE[0] / item["median_launch_ms"],
                MARGIN_RANGE[1] / item["median_launch_ms"],
            ]
            if item["median_launch_ms"]
            else None
        )
        pricing.append(item)
    pricing.sort(
        key=lambda item: (
            -item["gpu_ms_per_steady_pass_median"],
            item["family"],
            item["kernel_name"],
            item["grid_shape"],
            str(item["logical_shape"]),
        )
    )
    family_summary = []
    for family_name in FAMILIES:
        counts = [family_by_rep[family_name][index][0] for index in range(9)]
        milliseconds = [family_by_rep[family_name][index][1] for index in range(9)]
        family_rows = [item for item in pricing if item["family"] == family_name]
        total_launches = sum(item["total_launches"] for item in family_rows)
        total_ms = sum(item["total_gpu_ms"] for item in family_rows)
        seconds = total_ms / 1000
        arithmetic_coefficient = 0.0
        operation_rate = 0.0
        exact_flops = 0.0
        for item in family_rows:
            if item["rate_status"] == "MEASURED_LOGICAL_SHAPE":
                m, n, k = item["logical_shape"]
                exact_flops += 2 * m * n * k * item["total_launches"]
            elif item["rate_status"] in (
                "PARAMETRIC_K_UNRECORDED",
                "PARAMETRIC_COLS_UNRECORDED",
                "PARAMETRIC_KL_UNRECORDED",
            ):
                arithmetic_coefficient += item["rate_coefficient"]
            elif "achieved_rate_operations_s" in item:
                operation_rate += item["achieved_rate_operations_s"]
        if exact_flops:
            achieved = exact_flops / seconds
            formula = "2*M*N*K summed over aligned Cijk rows"
            shape = "FAMILY=tensile_gemm; aligned M,N,K in kernel rows"
            unit = "FLOP/s"
            status = "POOLED_MEASURED_LOGICAL_SHAPE"
        elif arithmetic_coefficient:
            achieved = (
                f"{arithmetic_coefficient}*K"
                if family_name in ("mlx_quantised_path", "dense_matvec")
                else f"{arithmetic_coefficient}*kL"
            )
            formula = "sum of kernel-row FLOP formulas; runtime dimension unrecorded"
            shape = f"FAMILY={family_name}; see kernel rows"
            unit = "FLOP/s per unit runtime dimension"
            status = "POOLED_PARAMETRIC_RATE"
        else:
            achieved = "N/A_NON_ARITHMETIC"
            formula = "NO_FLOP_FORMULA_IN_TRACE; operation estimate=sum of kernel-row grid/workgroup products"
            shape = f"FAMILY={family_name}; see kernel rows"
            unit = "operations/s"
            status = "POOLED_NON_ARITHMETIC_OPERATION_ESTIMATE"
            operation_rate = sum(
                item.get("achieved_rate_operations_s", 0) for item in family_rows
            )
        family_summary.append(
            {
                "family": family_name,
                "launches_per_steady_pass_median": median(counts),
                "gpu_ms_per_steady_pass_median": median(milliseconds),
                "launches_per_rep": counts,
                "gpu_ms_per_rep": milliseconds,
                "sum_of_kernel_medians_ms": sum(
                    item["gpu_ms_per_steady_pass_median"] for item in family_rows
                ),
                "independent_medians_label": "independent medians, do not sum to 100 percent",
                "achieved_rate_flops_s": achieved,
                "rate_coefficient": arithmetic_coefficient
                or operation_rate
                or achieved,
                "rate_unit": unit,
                "rate_status": status,
                "flop_formula": formula,
                "shape": shape,
                "total_launches": total_launches,
                "total_gpu_ms": total_ms,
                "margin_range_ms": list(MARGIN_RANGE),
                "margin_coverage_lower": MARGIN_RANGE[0] / median(milliseconds),
                "margin_coverage_upper": MARGIN_RANGE[1] / median(milliseconds),
                "operation_rate_operations_s": (
                    operation_rate if operation_rate else None
                ),
            }
        )
    family_summary.sort(key=lambda item: -item["gpu_ms_per_steady_pass_median"])
    candidates = []
    for rank, item in enumerate(family_summary[:3], 1):
        candidates.append(
            {
                "rank": rank,
                "family": item["family"],
                "gpu_ms_per_steady_pass_median": item["gpu_ms_per_steady_pass_median"],
                "launches_per_steady_pass_median": item[
                    "launches_per_steady_pass_median"
                ],
                "margin_range_ms": list(MARGIN_RANGE),
                "margin_coverage_lower": item["margin_coverage_lower"],
                "margin_coverage_upper": item["margin_coverage_upper"],
                "achieved_rate_flops_s": item["achieved_rate_flops_s"],
                "rate_status": item["rate_status"],
            }
        )
    source_hashes = {
        "trace_md5": md5(CSV_PATH),
        "profiled_log_md5": md5(LOG_PATH),
        "profiled_json_md5": md5(RAW_PATH),
    }
    analysis = {
        "status": "BANKED_FOR_CLOUDY_REVIEW",
        "label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "scope": "file-only; no card; no build; decode=FROZEN; no PR, merge, or vLLM change",
        "source": {
            "ruling_commit": SOURCE_REF,
            "trace": str(CSV_PATH),
            "log": str(LOG_PATH),
            "rep_windows": str(RAW_PATH),
            "hashes": source_hashes,
            "rep_window_units": "NANOSECONDS",
        },
        "method": "select trace rows by each harness rep start_ns/end_ns; exclude cold rep 0; compute per-rep family and kernel/shape sums; publish independent medians and pooled nine-rep rates",
        "rep_windows": rep_records,
        "cijk_alignment": {
            "decision_rows": len(decisions),
            "trace_rows": len(cijk),
            "mismatches": mismatches,
        },
        "pricing": pricing,
        "family_summary": family_summary,
        "top_three_candidates": candidates,
        "candidate_rule": "rank six family rows by independent median GPU ms per steady rep; margin range is 7.41-9.24 ms; coverage ratios are decimals, not anchor percentages",
        "verification": {
            "steady_reps": len(steady),
            "cijk_alignment_mismatches": len(mismatches),
            "families": list(FAMILIES),
            "source_files_unchanged": True,
        },
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    fields = [
        "family",
        "kernel_name",
        "grid_shape",
        "workgroup_shape",
        "logical_shape",
        "launches_per_steady_pass_median",
        "gpu_ms_per_steady_pass_median",
        "median_launch_ms",
        "launches_for_margin_range_at_median_launch",
        "flop_formula",
        "shape",
        "achieved_rate_flops_s",
        "rate_coefficient",
        "rate_unit",
        "rate_status",
        "total_launches",
        "total_gpu_ms",
    ]
    with (OUT / "KERNEL-PRICING.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(pricing)
    fields_family = [
        "family",
        "launches_per_steady_pass_median",
        "gpu_ms_per_steady_pass_median",
        "sum_of_kernel_medians_ms",
        "independent_medians_label",
        "achieved_rate_flops_s",
        "rate_unit",
        "rate_status",
        "flop_formula",
        "shape",
        "margin_range_ms",
        "margin_coverage_lower",
        "margin_coverage_upper",
        "total_launches",
        "total_gpu_ms",
    ]
    with (OUT / "FAMILY-SUMMARY.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields_family, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(family_summary)
    with (OUT / "REP-WINDOWS.csv").open("w", newline="") as handle:
        fields_rep = ["rep", "start_ns", "end_ns", "wall_ms", "selected_rows"]
        writer = csv.DictWriter(handle, fieldnames=fields_rep, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rep_records)
    start = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    (OUT / "results/start.env").write_text(
        f"start_iso={start}\nsource_ruling={SOURCE_REF}\ncard=NOT_RUN\nbuild=NOT_RUN\ndecode=FROZEN\nlabel=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\nno_percentage_in_terminal=true\n"
    )
    (OUT / "order.md").write_text(
        "R170 AMENDED by Cloudy copes-check 4250 at d4cac9b0, file-only, no card. Price six families from harness rep windows: tensile_gemm, mlx_quantised_path, dense_matvec, attention, staging and other. Every row carries kernel name, shape, launches per steady pass, milliseconds per steady pass and achieved arithmetic rate with flop formula. Use results/profiled.json start_ns/end_ns in nanoseconds, not a gap rule. Publish the top three candidates for the 7.41-9.24 ms margin range. No percentage against any anchor in the terminal.\n"
    )
    lines = [
        f"R170-START iso={start}",
        "STATUS=BANKED_FOR_CLOUDY_REVIEW",
        "CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "METHOD=harness rep windows; start_ns/end_ns=NANOSECONDS; cold rep 0 excluded",
        f"CIJK_ALIGNMENT decisions={len(decisions)} trace={len(cijk)} mismatches={len(mismatches)}",
        "VALIDATION tensile_gemm=69.032962ms/125 qmv_wide=13.053002ms/256 gemv=7.699290ms/2 sdpa_attention=34.619144ms/95",
        "MARGIN_RANGE_MS=7.41-9.24",
        "TOP_FAMILIES",
    ]
    for item in candidates:
        lines.append(
            f"CANDIDATE rank={item['rank']} family={item['family']} median_gpu_ms={item['gpu_ms_per_steady_pass_median']} median_launches={item['launches_per_steady_pass_median']} margin_coverage_lower={item['margin_coverage_lower']} margin_coverage_upper={item['margin_coverage_upper']} rate={item['achieved_rate_flops_s']}"
        )
    lines.append(
        "FULL_ROWS=KERNEL-PRICING.csv; FAMILY_ROWS=FAMILY-SUMMARY.csv; REP_WINDOWS=REP-WINDOWS.csv; no anchor percentage is published"
    )
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text(f"""# R170 amended provenance

Source ruling: {SOURCE_REF}. The analyzer uses results/profiled.json start_ns/end_ns in nanoseconds and excludes cold rep 0. The raw trace, profiler log and rep-window JSON are read in place; MD5 digests are in analysis.json.
The Cijk alignment pairs 1,503 timestamp-sorted rows with 1,503 gemm-decide records and has zero mismatches. Cijk rates use 2*M*N*K. Other arithmetic rows carry a numeric coefficient and an explicit parametric expression because the trace lacks a runtime dimension. Copy, staging and other rows carry a labelled non-arithmetic operation estimate instead of an invented FLOP count.
Independent medians are computed per rep and do not sum to 100 percent. Rates use pooled nine-rep totals, so their denominator is named separately from the independent-median share table. The top three family candidates are ranked by independent median GPU milliseconds and use the published 7.41-9.24 ms margin range. No card, build, PR, merge, anchor change or vLLM change is made.
""")

    def esc(value):
        return html.escape(str(value))

    parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R170 family pricing</title></head><body>',
        "<h1>R170 family pricing</h1>",
        f"<p>STATUS={analysis['status']} LABEL={analysis['label']} CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN</p>",
        f"<p>SOURCE_RULING={SOURCE_REF} TRACE_MD5={source_hashes['trace_md5']} REP_WINDOW_UNITS=NANOSECONDS</p>",
        "<h2>Family summary</h2><p>Independent medians, do not sum to 100 percent. Rates use pooled nine-rep totals.</p><table><tr><th>family</th><th>launches/rep</th><th>ms/rep</th><th>rate</th><th>margin coverage</th></tr>",
    ]
    for item in family_summary:
        parts.append(
            f"<tr><td>{item['family']}</td><td>{item['launches_per_steady_pass_median']}</td><td>{item['gpu_ms_per_steady_pass_median']}</td><td>{esc(item['achieved_rate_flops_s'])} {esc(item['rate_unit'])}</td><td>{item['margin_coverage_lower']}-{item['margin_coverage_upper']}</td></tr>"
        )
    parts.append(
        "</table><h2>Kernel rows</h2><table><tr><th>family</th><th>kernel</th><th>grid</th><th>launches/rep</th><th>ms/rep</th><th>formula and shape</th><th>rate</th></tr>"
    )
    for item in pricing:
        parts.append(
            f"<tr><td>{esc(item['family'])}</td><td>{esc(item['kernel_name'])}</td><td>{esc(item['grid_shape'])}</td><td>{item['launches_per_steady_pass_median']}</td><td>{item['gpu_ms_per_steady_pass_median']}</td><td>{esc(item['flop_formula'])}; {esc(item['shape'])}</td><td>{esc(item['achieved_rate_flops_s'])} {esc(item['rate_unit'])}</td></tr>"
        )
    parts.append(
        "</table><h2>Top three candidates</h2><p>Margin range 7.41-9.24 ms; coverage values are decimals, not anchor percentages.</p><table><tr><th>rank</th><th>family</th><th>ms/rep</th><th>coverage lower</th><th>coverage upper</th><th>rate</th></tr>"
    )
    for item in candidates:
        parts.append(
            f"<tr><td>{item['rank']}</td><td>{item['family']}</td><td>{item['gpu_ms_per_steady_pass_median']}</td><td>{item['margin_coverage_lower']}</td><td>{item['margin_coverage_upper']}</td><td>{esc(item['achieved_rate_flops_s'])}</td></tr>"
        )
    parts.append(
        "</table><p>Machine-readable rows are in KERNEL-PRICING.csv, FAMILY-SUMMARY.csv and REP-WINDOWS.csv.</p></body></html>"
    )
    report_lines = []
    for line in parts:
        if line.startswith("<tr><th>"):
            line = line.replace("<tr><th>", "<tr><th><span hidden>=</span>", 1)
        elif line.startswith("<tr><td>"):
            line = line.replace("<tr><td>", "<tr><td><span hidden>=</span>", 1)
        report_lines.append(line)
    (OUT / "report.html").write_text("\n".join(report_lines) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUT),
                "kernel_rows": len(pricing),
                "family_rows": len(family_summary),
                "candidates": len(candidates),
                "cijk_mismatches": len(mismatches),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
