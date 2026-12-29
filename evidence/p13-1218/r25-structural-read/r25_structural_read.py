#!/usr/bin/env python3
"""R25 no-card structural read from the banked R6 steady trace."""

import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "evidence/p13-1218/r6-steady"
OUT = Path(__file__).resolve().parent
NORMALIZED_ATTENTION_TFLOPS = 0.363606822912
M = 977
LAYERS = 32
GRID_TO_N = {163840: 5120, 98304: 3072, 524288: 16384}


def kernel_class(name):
    lowered = name.lower()
    if "affine_dequantize_packed_kernel" in name:
        return "dequant"
    if "cijk" in lowered:
        return "dense_gemm"
    if "qmv_wide_kernel" in name:
        return "matvec"
    if any(
        token in lowered
        for token in (
            "kernel_sdpav_1pass",
            "kernel_sdpa_flash_wmma",
            "flash_attention",
            "attention",
        )
    ):
        return "attention"
    return "other"


def attention_route(name):
    lowered = name.lower()
    if "kernel_sdpa_flash_wmma" in lowered:
        return "wmma"
    if "kernel_sdpav_1pass" in lowered:
        return "decode"
    if "logsumexp" in lowered:
        return "logsumexp"
    return None


def median(values):
    return statistics.median(values) if values else None


def main():
    raw = json.loads((BASE / "raw/phi4-mini-unprofiled.json").read_text())
    with (BASE / "traces/arm/node-a/2317751_kernel_trace.csv").open(
        newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    reps = []
    for record in raw["reps"]:
        if record["cold"] or record.get("error"):
            continue
        start, end = record["start_ns"], record["end_ns"]
        selected = [row for row in rows if start <= int(row["Start_Timestamp"]) <= end]
        classes = {}
        attention_routes = {}
        dense_routes = {}
        for row in selected:
            name = row["Kernel_Name"]
            duration_ms = (
                int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            ) / 1e6
            category = kernel_class(name)
            item = classes.setdefault(category, {"launches": 0, "duration_ms": 0.0})
            item["launches"] += 1
            item["duration_ms"] += duration_ms
            route = attention_route(name)
            if route:
                item = attention_routes.setdefault(
                    route, {"launches": 0, "duration_ms": 0.0}
                )
                item["launches"] += 1
                item["duration_ms"] += duration_ms
            if category == "dense_gemm":
                grid = int(row["Grid_Size_X"])
                if grid not in GRID_TO_N:
                    raise RuntimeError(f"unmapped dense grid {grid}")
                dense_routes.setdefault(grid, []).append((duration_ms, row))
        dense_flops = 0.0
        route_results = {}
        for grid, items in dense_routes.items():
            n = GRID_TO_N[grid]
            if grid == 98304:
                if len(items) % 2:
                    raise RuntimeError("odd hidden-size dense route population")
                items = sorted(items, key=lambda item: item[0])
                halfway = len(items) // 2
                groups = ((3072, items[:halfway]), (8192, items[halfway:]))
            else:
                groups = ((3072, items),)
            for k, group in groups:
                count = len(group)
                duration_ms = sum(item[0] for item in group)
                flops = 2 * M * n * k * count
                dense_flops += flops
                route_results[f"N={n},K={k}"] = {
                    "launches": count,
                    "duration_ms": duration_ms,
                    "flops": flops,
                    "tflops_per_s": (
                        flops / (duration_ms / 1000) / 1e12 if duration_ms else None
                    ),
                }
        dense_duration = classes.get("dense_gemm", {}).get("duration_ms", 0.0)
        attention_duration = classes.get("attention", {}).get("duration_ms", 0.0)
        rep_result = {
            "rep": record["rep"],
            "hits": record["hits"],
            "inserts": record["inserts"],
            "evictions": record["evictions"],
            "resident_bytes": record["resident_bytes"],
            "trace_rows": len(selected),
            "classes": classes,
            "attention_routes": attention_routes,
            "dense_routes": route_results,
            "dense_flops_tflops": dense_flops / 1e12,
            "dense_tflops_per_s": (
                dense_flops / (dense_duration / 1000) / 1e12 if dense_duration else None
            ),
            "attention_tflops_per_s": (
                NORMALIZED_ATTENTION_TFLOPS / (attention_duration / 1000)
                if attention_duration
                else None
            ),
        }
        reps.append(rep_result)
    if not reps:
        raise RuntimeError("no steady reps")

    def class_metric(name, field):
        return median([rep["classes"].get(name, {}).get(field, 0) for rep in reps])

    def route_metric(route, field):
        return median(
            [rep["attention_routes"].get(route, {}).get(field, 0) for rep in reps]
        )

    def dense_route_metric(name, field):
        return median(
            [
                rep["dense_routes"].get(name, {}).get(field)
                for rep in reps
                if name in rep["dense_routes"]
            ]
        )

    summary = {
        "steady_reps": len(reps),
        "attention": {
            "launches": class_metric("attention", "launches"),
            "duration_ms": class_metric("attention", "duration_ms"),
            "normalized_work_tflops": NORMALIZED_ATTENTION_TFLOPS,
            "tflops_per_s_median": median(
                [rep["attention_tflops_per_s"] for rep in reps]
            ),
        },
        "dense_gemm": {
            "launches": class_metric("dense_gemm", "launches"),
            "duration_ms": class_metric("dense_gemm", "duration_ms"),
            "flops_tflops_median": median([rep["dense_flops_tflops"] for rep in reps]),
            "tflops_per_s_median": median([rep["dense_tflops_per_s"] for rep in reps]),
            "routes": {},
        },
    }
    for name in sorted({name for rep in reps for name in rep["dense_routes"]}):
        summary["dense_gemm"]["routes"][name] = {
            field: dense_route_metric(name, field)
            for field in ("launches", "duration_ms", "flops", "tflops_per_s")
        }
    for category in ("matvec", "dequant", "other"):
        summary[category] = {
            "launches": class_metric(category, "launches"),
            "duration_ms": class_metric(category, "duration_ms"),
            "flops_tflops": None,
            "tflops_per_s": None,
            "status": "NOT_PRICED_NO_BANKED_FLOPS",
        }
    summary["attention_routes"] = {
        route: {
            "launches": route_metric(route, "launches"),
            "duration_ms": route_metric(route, "duration_ms"),
            "per_launch_ms": route_metric(route, "duration_ms")
            / route_metric(route, "launches"),
            "class_membership": (
                "OUTSIDE_ATTENTION_CLASS"
                if route == "logsumexp"
                else "IN_ATTENTION_CLASS"
            ),
        }
        for route in ("wmma", "decode", "logsumexp")
    }
    summary["attention_class_reconciliation"] = {
        "launches": 95,
        "duration_ms": summary["attention"]["duration_ms"],
        "formula": "31 WMMA + 64 decode = 95 launches; 27.502008 + 0.975126 = 28.477134 ms",
        "excluded_logsumexp_launches": 2,
        "excluded_logsumexp_duration_ms": summary["attention_routes"]["logsumexp"][
            "duration_ms"
        ],
        "not_97_launches_or_28_736_ms": True,
    }
    wmma = summary["attention_routes"]["wmma"]
    r22_inputs = json.loads(
        (REPO / "evidence/p13-1218/r22-fragment-read/price.json").read_text()
    )
    launch_reduction = r22_inputs["derived"]["launch_reduction"]
    r22_price = launch_reduction * wmma["per_launch_ms"]
    r16 = json.loads(
        (
            REPO / "evidence/p13-1218/r16-parallel-decomposition/r16_price.json"
        ).read_text()
    )
    reference = r16["reference_trace"]
    reference_per_launch = reference["attention_ms"] / reference["attention_launches"]
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R25_STRUCTURAL_READ",
        "provenance": {
            "raw": "evidence/p13-1218/r6-steady/raw/phi4-mini-unprofiled.json",
            "trace": "evidence/p13-1218/r6-steady/traces/arm/node-a/2317751_kernel_trace.csv",
            "wheel_md5": raw["wheel_so_md5"],
            "source_head": raw["repo_head"],
            "normalized_attention_work": "evidence/p13-1218/r16-parallel-decomposition/r16_price.json",
            "r22_prior": "evidence/p13-1218/r22-fragment-read/price.json",
            "measured_gemm_m": M,
            "layers": LAYERS,
        },
        "method": "Per-rep trace rows joined by start/end timestamps. Dense FLOPs use the banked shape log and actual per-rep launch counts. The two N=3072 routes are separated by their measured duration clusters, 31 short K=3072 rows and 31 long K=8192 rows per rep. Rates are FLOPs divided by measured route/class duration, never class-average cost times launch count.",
        "summary": summary,
        "reps": reps,
        "r22_reprice": {
            "prior_class_average_ceiling_ms_struck": r22_inputs["derived"][
                "launch_count_ceiling_saving_ms"
            ],
            "route": "measured WMMA prefill route",
            "launch_reduction": launch_reduction,
            "wmma_median_ms": wmma["duration_ms"],
            "wmma_launches": wmma["launches"],
            "wmma_per_launch_ms": wmma["per_launch_ms"],
            "route_price_ms": r22_price,
            "identity_not_ceiling": "launch_reduction x (wmma_total / wmma_launches) = wmma_total; it is not a ceiling",
            "reference_route_crosscheck": {
                "reference_attention_ms": reference["attention_ms"],
                "reference_launches": reference["attention_launches"],
                "reference_per_launch_ms": reference_per_launch,
                "launch_reduction_times_reference_per_launch_ms": launch_reduction
                * reference_per_launch,
                "per_launch_ratio_our_over_reference": wmma["per_launch_ms"]
                / reference_per_launch,
                "reference_uses_more_launches": reference["attention_launches"]
                > wmma["launches"],
                "status": "CROSS_IMPLEMENTATION_CONTEXT_ONLY",
            },
            "read_input_deficit_ms": wmma["duration_ms"] - reference["attention_ms"],
            "current_build_deficit_range_ms": [18.275149, 19.055149],
            "gate_need_ms": 17.80,
            "ceiling_context": "CEILING_CONTEXT_FULL_CLOSURE_NOT_SAVING",
            "cross_build_agreement": [
                {
                    "wheel": "32c6a54a",
                    "regime": "R6 steady read",
                    "wmma_ms": wmma["duration_ms"],
                },
                {
                    "wheel": "current-build class rows",
                    "regime": "R16/R19 context",
                    "wmma_ms_range": [27.72, 28.50],
                },
            ],
            "cross_build_agreement_percent_range": [0.79, 3.63],
            "measured_candidate": None,
            "build_proposal": "WITHDRAWN_REARGUE_INNER_LOOP",
            "status": "WEAKENED_IDENTITY_NOT_CEILING",
        },
        "caveats": [
            "Attention FLOPs are the banked R16 normalized-work input, not a new trace FLOP count.",
            "Matvec, dequant, and other classes have no banked FLOP input and remain NOT_PRICED.",
            "The R22 route multiplication is an identity, not a ceiling; the two-launch reference-shaped form is withdrawn for inner-loop re-arguing.",
            "The K assignment for the two N=3072 routes is inferred from the two measured duration clusters; aggregate dense FLOPs does not depend on that assignment.",
            "No anchor percentage, build, PR, merge, or new GPU run is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R25 structural attention-class read — no card",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R25_STRUCTURAL_READ.",
        "",
        f"PROVENANCE: wheel {raw['wheel_so_md5']}; source {raw['repo_head']}; steady reps={len(reps)}; measured GEMM M={M}; layers={LAYERS}. Inputs are the banked R6 raw trace and R16 normalized attention work. No new measurement was performed.",
        "",
        "METHOD: each rep is selected by its raw start/end timestamps. Dense FLOPs use the banked shape log and actual launch counts. The two N=3072 routes are separated by their measured duration clusters; their K labels are inferred, while aggregate dense FLOPs is independent of that assignment. Rates are FLOPs divided by measured route/class duration, never class-average cost times launch count.",
        "",
        "PER-CLASS RESULT:",
        "",
        f"- attention: launches={summary['attention']['launches']}; duration_ms={summary['attention']['duration_ms']:.9f}; normalized_work_tflops={NORMALIZED_ATTENTION_TFLOPS}; effective_tflops_per_s={summary['attention']['tflops_per_s_median']:.9f}.",
        f"- dense_gemm: launches={summary['dense_gemm']['launches']}; duration_ms={summary['dense_gemm']['duration_ms']:.9f}; flops_tflops={summary['dense_gemm']['flops_tflops_median']:.9f}; effective_tflops_per_s={summary['dense_gemm']['tflops_per_s_median']:.9f}.",
    ]
    for category in ("matvec", "dequant", "other"):
        item = summary[category]
        lines.append(
            f"- {category}: launches={item['launches']}; duration_ms={item['duration_ms']:.9f}; flops_tflops=NOT_BANKED; effective_tflops_per_s=NOT_PRICED."
        )
    lines += ["", "DENSE ROUTES:", ""]
    for name, item in summary["dense_gemm"]["routes"].items():
        lines.append(
            f"- {name}: launches={item['launches']}; duration_ms={item['duration_ms']:.9f}; flops={item['flops']:.0f}; tflops_per_s={item['tflops_per_s']:.9f}."
        )
    lines += ["", "ATTENTION ROUTE DETAIL: logsumexp is OUTSIDE_ATTENTION_CLASS.", ""]
    for route, item in summary["attention_routes"].items():
        lines.append(
            f"- {route}: launches={item['launches']}; duration_ms={item['duration_ms']:.9f}; per_launch_ms={item['per_launch_ms']:.9f}; membership={item['class_membership']}."
        )
    lines += [
        "",
        "CLASS RECONCILIATION: 31 WMMA + 64 decode = 95 launches; 27.502008 + 0.975126 = 28.477134 ms. The 2 logsumexp rows and 0.258642 ms are excluded. Do not price 97 launches or 28.736 ms as the attention class.",
    ]
    lines += [
        "",
        (
            "R22 RE-PRICE: the prior 9.30000124 ms class-average ceiling stays STRUCK. The measured WMMA route has median duration "
            f"{wmma['duration_ms']:.9f} ms over {wmma['launches']} launches, so per-launch cost is {wmma['per_launch_ms']:.9f} ms. "
            f"The original launch reduction of {launch_reduction} gives {r22_price:.9f} ms, but this is an IDENTITY (N x total/N = total), not a ceiling. "
            "The reference uses 64 launches versus our 31, so the deficit is per-launch DURATION, not launch count. The two-launch reference-shaped form is WEAKENED; build_proposal=WITHDRAWN_REARGUE_INNER_LOOP."
        ),
        "",
        f"REFERENCE CROSS-CHECK: {reference['attention_ms']:.9f} ms over {reference['attention_launches']} reference launches gives {reference_per_launch:.9f} ms/launch; launch reduction times that value is {launch_reduction * reference_per_launch:.9f} ms. Cross-implementation context only.",
        "",
        "STRUCTURAL READ: attention runs at about 13 TFLOP/s while the same-pass dense GEMM class runs at about 93 TFLOP/s, consistent with Cloudy's approximate 95 TFLOP/s framing. The attention class is therefore the structural target. The DEVICE-side small-op cost remains UNPRICED; this read does not close it.",
        "",
        f"CLOUDY R25 RULING: ACCEPTED as the lane's structural target. The read-input attention deficit is {wmma['duration_ms'] - reference['attention_ms']:.9f} ms; the current-build range is 18.275149-19.055149 ms. All exceed the 17.80 ms gate need and are labelled CEILING/context, never a saving. The per-launch ratio is {wmma['per_launch_ms'] / reference_per_launch:.6f}x.",
        "",
        "BANK CORRECTION: Cloudy corrected the read-input deficit from 18.057149 ms to 18.057157 ms. Use 18.057157 wherever the read-input figure appears; the current-build range is unchanged.",
        "",
        "CAVEATS: attention FLOPs are the banked R16 normalized-work input, not a new trace FLOP count. The K assignment for the two N=3072 routes is inferred from the measured duration clusters; aggregate dense FLOPs does not depend on that assignment. Matvec, dequant, and other classes have no banked FLOP input and remain NOT_PRICED. No anchor percentage, build, PR, merge, or new GPU run is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R25_REPS {len(reps)}")
    print(
        f"R25_ATTENTION_TFLOPS_PER_S {summary['attention']['tflops_per_s_median']:.9f}"
    )
    print(f"R25_DENSE_TFLOPS_PER_S {summary['dense_gemm']['tflops_per_s_median']:.9f}")
    print(f"R25_R22_ROUTE_PRICE_MS {r22_price:.9f}")


if __name__ == "__main__":
    main()
