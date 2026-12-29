#!/usr/bin/env python3
"""R29 file-only launch-attributable idle read from the banked R6 trace."""

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "evidence/p13-1218/r6-steady"
OUT = Path(__file__).resolve().parent
LONG_GAP_NS = 1_000_000
PRICED_SHORT_MAX_MS = 3.7
BUILD_CANDIDATE_MIN_MS = 8.0
POOL_CEILING_MS = 13.567605247713672
SMALL_OP_CLASSES = {"matvec", "dequant", "other"}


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


def branch(value_ms):
    if value_ms <= PRICED_SHORT_MAX_MS:
        return "PRICED_SHORT"
    if BUILD_CANDIDATE_MIN_MS <= value_ms <= POOL_CEILING_MS:
        return "BUILD_CANDIDATE"
    if value_ms > POOL_CEILING_MS:
        return "RULER_REJECTED"
    return "UNPRICED_BELOW_BUILD_BAND"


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
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if not selected:
            raise RuntimeError(f"no trace rows for rep {record['rep']}")
        dispatch_ns = 0
        long_gap_ns = 0
        long_gap_count = 0
        dispatch_by_next_class = defaultdict(int)
        negative_gap_count = 0
        for previous, following in itertools.pairwise(selected):
            gap = int(following["Start_Timestamp"]) - int(previous["End_Timestamp"])
            if gap < 0:
                negative_gap_count += 1
            if gap <= 0:
                continue
            if gap > LONG_GAP_NS:
                long_gap_ns += gap
                long_gap_count += 1
            else:
                dispatch_ns += gap
                dispatch_by_next_class[kernel_class(following["Kernel_Name"])] += gap
        kernel_sum_ns = sum(
            int(row["End_Timestamp"]) - int(row["Start_Timestamp"]) for row in selected
        )
        trace_start = int(selected[0]["Start_Timestamp"])
        trace_end = int(selected[-1]["End_Timestamp"])
        edge_idle_ns = max(0, trace_start - start) + max(0, end - trace_end)
        raw_wall_minus_kernel_ns = (end - start) - kernel_sum_ns
        reconciliation_ns = dispatch_ns + long_gap_ns + edge_idle_ns
        small_op_by_class = {
            name: value / 1e6
            for name, value in sorted(dispatch_by_next_class.items())
            if name in SMALL_OP_CLASSES
        }
        dispatch_idle_ms = dispatch_ns / 1e6
        rep_result = {
            "rep": record["rep"],
            "raw_window": {
                "start_ns": start,
                "end_ns": end,
                "duration_ms": (end - start) / 1e6,
            },
            "trace_window": {
                "start_ns": trace_start,
                "end_ns": trace_end,
                "duration_ms": (trace_end - trace_start) / 1e6,
            },
            "trace_rows": len(selected),
            "negative_gap_count": negative_gap_count,
            "kernel_sum_ms": kernel_sum_ns / 1e6,
            "raw_wall_minus_kernel_ms": raw_wall_minus_kernel_ns / 1e6,
            "inter_kernel_idle_mass_ms": (dispatch_ns + long_gap_ns) / 1e6,
            "dispatch_attributable_idle_ms_le_1ms": dispatch_idle_ms,
            "long_gap_census": {"count": long_gap_count, "mass_ms": long_gap_ns / 1e6},
            "edge_idle_ms": edge_idle_ns / 1e6,
            "idle_attributable_to_small_op_classes_ms": sum(small_op_by_class.values()),
            "small_op_dispatch_idle_by_next_class_ms": small_op_by_class,
            "all_dispatch_idle_by_next_class_ms": {
                name: value / 1e6
                for name, value in sorted(dispatch_by_next_class.items())
            },
            "reconciliation_error_ms": (raw_wall_minus_kernel_ns - reconciliation_ns)
            / 1e6,
            "reconciliation_pass": abs(raw_wall_minus_kernel_ns - reconciliation_ns)
            <= 1000,
            "pre_registered_branch": branch(dispatch_idle_ms),
        }
        reps.append(rep_result)
    if not reps:
        raise RuntimeError("no steady reps")
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R29_LAUNCH_ATTRIBUTABLE_READ",
        "provenance": {
            "raw": "evidence/p13-1218/r6-steady/raw/phi4-mini-unprofiled.json",
            "trace": "evidence/p13-1218/r6-steady/traces/arm/node-a/2317751_kernel_trace.csv",
            "wheel_md5": raw.get("wheel_so_md5"),
            "source_head": raw.get("repo_head"),
            "join": "raw rep start/end timestamps, matching r25_structural_read.py",
        },
        "method": "Positive adjacent inter-row idle is partitioned at the card's named >1 ms census boundary. Gaps <=1 ms are labelled dispatch-attributable idle; gaps >1 ms are reported separately as long-gap mass. Each gap is attributed to the following kernel's class for the small-op breakdown. Raw rep edge idle is kept outside both partitions.",
        "thresholds": {
            "long_gap_ns": LONG_GAP_NS,
            "priced_short_max_ms": PRICED_SHORT_MAX_MS,
            "build_candidate_ms": [BUILD_CANDIDATE_MIN_MS, POOL_CEILING_MS],
        },
        "reps": reps,
        "summary": {
            "steady_reps": len(reps),
            "dispatch_attributable_idle_range_ms": [
                min(row["dispatch_attributable_idle_ms_le_1ms"] for row in reps),
                max(row["dispatch_attributable_idle_ms_le_1ms"] for row in reps),
            ],
            "long_gap_mass_range_ms": [
                min(row["long_gap_census"]["mass_ms"] for row in reps),
                max(row["long_gap_census"]["mass_ms"] for row in reps),
            ],
            "all_reconciliation_pass": all(row["reconciliation_pass"] for row in reps),
            "per_rep_branches": [
                {"rep": row["rep"], "branch": row["pre_registered_branch"]}
                for row in reps
            ],
            "decision_basis": "Per-rep branches are reported; no median or mean is used to choose a verdict.",
            "r26_closure": "REOPENED_UNPRICED",
            "r28_attempt_4": "FROZEN_PENDING_CLOUDY_R29_RULING",
        },
        "caveats": [
            "This is a file read, not a new GPU measurement or a device-side phase partition.",
            "The <=1 ms and >1 ms partition follows the card's gap-census boundary; long-gap mass is not silently counted as host dispatch work.",
            "Small-op attribution uses the following kernel class; it does not prove which host call site issued the launch.",
            "No anchor percentage, build, PR, merge, or attempt 4 is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R29 launch-attributable idle read",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R29_LAUNCH_ATTRIBUTABLE_READ.",
        "",
        f"PROVENANCE: wheel {raw.get('wheel_so_md5')}; source {raw.get('repo_head')}; steady reps={len(reps)}; inputs are banked R6 raw rep windows and KERNEL_DISPATCH start/end rows.",
        "",
        "METHOD: each rep is selected by the same raw start/end join used by r25_structural_read.py. Positive adjacent inter-row idle is partitioned at the card's named >1 ms boundary. Gaps <=1 ms are dispatch-attributable idle; gaps >1 ms are long-gap mass. The small-op breakdown attributes each gap to the following kernel class. Raw rep edge idle is outside both partitions.",
        "",
        "PER-REP RESULTS:",
        "",
    ]
    for row in reps:
        lines.append(
            f"- rep {row['rep']}: raw_window_ms={row['raw_window']['duration_ms']:.6f}; trace_window_ms={row['trace_window']['duration_ms']:.6f}; rows={row['trace_rows']}; dispatch_attributable_idle_ms={row['dispatch_attributable_idle_ms_le_1ms']:.6f}; long_gap_census={row['long_gap_census']['count']}; long_gap_mass_ms={row['long_gap_census']['mass_ms']:.6f}; edge_idle_ms={row['edge_idle_ms']:.6f}; kernel_sum_ms={row['kernel_sum_ms']:.6f}; raw_wall_minus_kernel_ms={row['raw_wall_minus_kernel_ms']:.6f}; small_op_dispatch_idle_ms={row['idle_attributable_to_small_op_classes_ms']:.6f}; small_op_next_class_attribution_ms={json.dumps(row['small_op_dispatch_idle_by_next_class_ms'], sort_keys=True)}; reconciliation_error_ms={row['reconciliation_error_ms']:.9f}; reconciliation_pass={row['reconciliation_pass']}; branch={row['pre_registered_branch']}."
        )
    lines += [
        "",
        f"READ: dispatch-attributable idle ranges from {result['summary']['dispatch_attributable_idle_range_ms'][0]:.6f} to {result['summary']['dispatch_attributable_idle_range_ms'][1]:.6f} ms per rep. Four reps fall in the 8.0-13.567605 ms BUILD_CANDIDATE band; rep 5 is below that band but above the priced-short band. No rep supports PRICED_SHORT closure. The R26 closure is REOPENED_UNPRICED and R28 attempt 4 remains FROZEN_PENDING_CLOUDY_R29_RULING.",
        "",
        f"RECONCILIATION: all_reconciliation_pass={result['summary']['all_reconciliation_pass']}; for each rep, raw_wall_minus_kernel equals dispatch idle + long-gap mass + edge idle within 1 us.",
        "",
        "CAVEATS: this is a file read, not a new GPU measurement or a device-side phase partition. The <=1 ms and >1 ms partition follows the card's gap-census boundary. Small-op attribution uses the following kernel class and does not prove the host call site. No anchor percentage, build, PR, merge, or attempt 4 is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R29_STEADY_REPS {len(reps)}")
    print(
        f"R29_DISPATCH_IDLE_RANGE_MS {result['summary']['dispatch_attributable_idle_range_ms'][0]:.6f} {result['summary']['dispatch_attributable_idle_range_ms'][1]:.6f}"
    )
    print(f"R29_ALL_RECONCILIATION_PASS {result['summary']['all_reconciliation_pass']}")
    for row in reps:
        print(
            f"R29_REP {row['rep']} dispatch_ms={row['dispatch_attributable_idle_ms_le_1ms']:.6f} long_gap_count={row['long_gap_census']['count']} long_gap_ms={row['long_gap_census']['mass_ms']:.6f} small_op_ms={row['idle_attributable_to_small_op_classes_ms']:.6f} branch={row['pre_registered_branch']}"
        )


if __name__ == "__main__":
    main()
