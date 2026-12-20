#!/usr/bin/env python3
"""Apply Cloudy's R87 file-only correction to the preserved raw attempt."""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent
)
PASSES = {"fix": 12, "reference": 10}
# Preserved Neon epoch-to-monotonic offset from the corrected R87 analysis.
EPOCH_TO_MONOTONIC_OFFSET_NS = 1796278342890111012


def load(path):
    return json.loads(Path(path).read_text())


def iso(ns):
    return (
        datetime.fromtimestamp(ns / 1e9, timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def trace_path(leg):
    paths = sorted((ROOT / f"trace-{leg}").rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{leg}: expected one trace, found {len(paths)}")
    return paths[0]


def kernel_rows(leg):
    rows = {}
    with trace_path(leg).open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            name = row.get("Kernel_Name") or "(unnamed)"
            entry = rows.setdefault(
                name,
                {
                    "kernel_name": name,
                    "launches": 0,
                    "gpu_ms_total": 0.0,
                    "vgpr": set(),
                    "lds_block_size": set(),
                    "workgroup": set(),
                },
            )
            entry["launches"] += 1
            entry["gpu_ms_total"] += (
                int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            ) / 1e6
            entry["vgpr"].add(row.get("VGPR_Count", ""))
            entry["lds_block_size"].add(row.get("LDS_Block_Size", ""))
            entry["workgroup"].add(
                "x".join(
                    row.get(key, "")
                    for key in (
                        "Workgroup_Size_X",
                        "Workgroup_Size_Y",
                        "Workgroup_Size_Z",
                    )
                )
            )
    result = []
    for entry in rows.values():
        entry["vgpr"] = sorted(entry["vgpr"])
        entry["lds_block_size"] = sorted(entry["lds_block_size"])
        entry["workgroup"] = sorted(entry["workgroup"])
        entry["passes"] = PASSES[leg]
        entry["launches_per_pass"] = entry["launches"] / PASSES[leg]
        entry["gpu_ms_per_pass"] = entry["gpu_ms_total"] / PASSES[leg]
        entry["ms_per_launch"] = (
            entry["gpu_ms_total"] / entry["launches"] if entry["launches"] else None
        )
        result.append(entry)
    return sorted(result, key=lambda row: row["kernel_name"])


def group_value(rows, needle, leg):
    selected = [row for row in rows if needle in row["kernel_name"]]
    return {
        "launches": sum(row["launches"] for row in selected),
        "gpu_ms_total": sum(row["gpu_ms_total"] for row in selected),
        "gpu_ms_per_pass": sum(row["gpu_ms_per_pass"] for row in selected),
    }


def fix_window(path):
    rows = load(path)["reps"]
    start = min(row["start_ns"] for row in rows) + EPOCH_TO_MONOTONIC_OFFSET_NS
    end = max(row["end_ns"] for row in rows) + EPOCH_TO_MONOTONIC_OFFSET_NS
    return iso(start), iso(end)


def reference_window(path):
    rows = load(path)["records"]
    return iso(min(row["start_ns"] for row in rows)), iso(
        max(row["end_ns"] for row in rows)
    )


def machine_time():
    env = dict(
        line.split("=", 1)
        for line in (ROOT / "session.env").read_text().splitlines()
        if "=" in line
    )
    legs = [
        (
            "FIX unprofiled",
            False,
            fix_window(ROOT / "raw/fix-unprofiled/phi4-mini-unprofiled.json"),
        ),
        (
            "FIX profiled",
            True,
            fix_window(ROOT / "raw/fix-profiled/phi4-mini-unprofiled.json"),
        ),
        (
            "REFERENCE unprofiled",
            False,
            reference_window(ROOT / "raw/reference-unprofiled.json"),
        ),
        (
            "REFERENCE profiled",
            True,
            reference_window(ROOT / "raw/reference-profiled.json"),
        ),
    ]
    return {
        "session_start": iso(int(env["start_epoch"]) * 10**9),
        "session_done": iso(int(env["done_epoch"]) * 10**9),
        "machine_time_s": int(env["machine_time_s"]),
        "cap_s": int(env["cap_s"]),
        "runner_timeout": int(env["runner_timeout"]),
        "analysis_manual": int(env["analysis_manual"]),
        "timestamp_basis": "FIX monotonic plus preserved epoch offset; REFERENCE epoch records",
        "legs": [
            {"leg": name, "profiled": profiled, "start": window[0], "done": window[1]}
            for name, profiled, window in legs
        ],
        "note": "Per-leg START/DONE are measured record windows. The session total includes profiler overhead, server cleanup, and the outer timeout; profiled walls are inflated and are not graded walls.",
    }


def original_family(original, leg, family):
    for row in original.get(leg, {}).get("families", []):
        if row["family"] == family:
            return f"{row['gpu_ms_per_rep']} ms/rep; {row['launches_per_rep']} launches/rep"
    return "not present"


def original_broad(original, leg, broad_class):
    for row in original.get(leg, {}).get("broad_classes", []):
        if row["class"] == broad_class:
            return f"{row['gpu_ms_per_rep']} ms/rep; {row['launches_per_rep']} launches/rep"
    return "not present"


def main():
    original_path = ROOT / "results-original.json"
    terminal_original_path = ROOT / "terminal-original.md"
    if not original_path.exists():
        original_path.write_bytes((ROOT / "results.json").read_bytes())
    if not terminal_original_path.exists():
        terminal_original_path.write_bytes((ROOT / "terminal.md").read_bytes())
    original = load(original_path)
    legs = {leg: kernel_rows(leg) for leg in PASSES}
    cloudy = {
        "fix_matrix_ms_per_pass": 67.72,
        "fix_prefill_attention_ms_per_pass": 41.72,
        "fix_decode_attention_ms_per_pass": 2.79,
        "fix_decode_attention_launches": 1301,
        "fix_decode_attention_gpu_ms_total": 33.44,
        "reference_matrix_ms_per_pass": 66.01,
        "reference_attention_ms_per_pass": 9.45,
        "reference_attention_launches_per_pass": 70.4,
        "prize_ceiling_ms": 32.27,
        "gate_requirement_ms": 21.95,
    }
    csv_groups = {
        "fix_matrix_cijk": group_value(legs["fix"], "Cijk_", "fix"),
        "fix_prefill_kernel_sdpa_flash_wmma": group_value(
            legs["fix"], "kernel_sdpa_flash_wmma", "fix"
        ),
        "fix_decode_kernel_sdpav_1pass": group_value(
            legs["fix"], "kernel_sdpav_1pass", "fix"
        ),
        "reference_matrix_all_mul_mat": group_value(
            legs["reference"], "mul_mat", "reference"
        ),
        "reference_attention_flash_variants": {
            "launches": sum(
                row["launches"]
                for row in legs["reference"]
                if "flash_attn_ext_f16" in row["kernel_name"]
                or "flash_attn_tile" in row["kernel_name"]
            ),
            "gpu_ms_total": sum(
                row["gpu_ms_total"]
                for row in legs["reference"]
                if "flash_attn_ext_f16" in row["kernel_name"]
                or "flash_attn_tile" in row["kernel_name"]
            ),
        },
    }
    csv_groups["reference_attention_flash_variants"]["gpu_ms_per_pass"] = (
        csv_groups["reference_attention_flash_variants"]["gpu_ms_total"]
        / PASSES["reference"]
    )
    comparison = [
        {
            "leg": "FIX",
            "class": "matrix",
            "old_void": original_broad(original, "fix", "matrix_dense")
            + "; Cijk family="
            + original_family(original, "fix", "cijk_dequant_rocblas"),
            "cloudy": "67.72 ms/pass",
            "tracked_csv": csv_groups["fix_matrix_cijk"],
        },
        {
            "leg": "FIX",
            "class": "prefill attention",
            "old_void": original_family(original, "fix", "attention"),
            "cloudy": "41.72 ms/pass; 373 launches / 12 passes",
            "tracked_csv": csv_groups["fix_prefill_kernel_sdpa_flash_wmma"],
        },
        {
            "leg": "FIX",
            "class": "decode attention",
            "old_void": "merged into the old attention family",
            "cloudy": "2.79 ms/pass; Cloudy ruling preserves 1,301 launches and 33.44 ms total",
            "tracked_csv": csv_groups["fix_decode_kernel_sdpav_1pass"],
        },
        {
            "leg": "REFERENCE",
            "class": "matrix",
            "old_void": original_family(original, "reference", "matrix_other"),
            "cloudy": "66.01 ms/pass; grouped matrix read",
            "tracked_csv": csv_groups["reference_matrix_all_mul_mat"],
        },
        {
            "leg": "REFERENCE",
            "class": "attention",
            "old_void": original_family(original, "reference", "attention"),
            "cloudy": "9.45 ms/pass; 70.4 launches/pass",
            "tracked_csv": csv_groups["reference_attention_flash_variants"],
        },
    ]
    timing = machine_time()
    correction = {
        "status": "R87_CORRECTED_FILE_ONLY",
        "source": "Cloudy R87 ruling 2026-12-20; no card, build, PR change, decode, or vLLM change",
        "pass_counts": PASSES,
        "cloudy_ruling_figures": cloudy,
        "comparison": comparison,
        "legs": legs,
        "machine_time": timing,
        "audit_notes": [
            "The old FIX table is VOID on normalisation: it divided by 10 instead of the trace's 12 prefill passes and merged prefill and decode attention kernels.",
            "Cloudy's grouped reference matrix figure includes mul_mat_vec_q rows; the exact-name table keeps every kernel separate.",
            "The tracked FIX CSV exact-name kernel_sdpav_1pass row is 928 launches and 14.313228 ms total; Cloudy's ruling figure is 1,301 launches and 33.44 ms total. Both populations are retained for review.",
            "Cloudy's 9.45 ms REFERENCE attention figure is the corrected median basis; the whole-trace sum divided by 10 is reported separately in the exact-name table.",
        ],
    }
    (ROOT / "kernel-table.json").write_text(
        json.dumps(correction, indent=2, sort_keys=True) + "\n"
    )
    corrected = dict(original)
    corrected["status"] = "R87_CORRECTED_FILE_ONLY"
    corrected["fix_table_void_normalisation"] = True
    corrected["correction"] = {
        "kernel_table": "kernel-table.json",
        "read_iii": "FIRED",
        "attention_target_one": True,
        "prize_ceiling_ms": cloudy["prize_ceiling_ms"],
        "gate_requirement_ms": cloudy["gate_requirement_ms"],
        "serialisation_caveat": "Kernel-time savings convert to wall savings only if the work is serialised; the prize is a ceiling, not a promise.",
    }
    corrected["reads"] = dict(original.get("reads", {}))
    corrected["reads"]["i_fix_partition_within_15_percent"] = {
        "status": "VOID_NORMALISATION",
        "action": "OLD_FIX_TABLE_VOID; BOARD_NOT_SETTLED_ON_THAT_TABLE",
    }
    corrected["reads"]["iii_reference_attention_at_most_10_ms"] = {
        "status": "FIRED",
        "action": "ATTENTION_TARGET_ONE_CONFIRMED_ON_CORRECTED_BASIS",
    }
    (ROOT / "results.json").write_text(
        json.dumps(corrected, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R87 corrected file-only terminal",
        "",
        "STATUS: R87_CORRECTED_FILE_ONLY. Cloudy accepted the REFERENCE leg and ruled the FIX table VOID on normalisation. No card run, build, PR change, decode, answer-key change, precision move, anchor change, or vLLM touch.",
        "",
        "RULING: read (iii) FIRED on the corrected basis. ATTENTION IS TARGET ONE, measured on both sides. Cloudy's prize ceiling is 32.27 ms against its stated 21.95 ms gate requirement. Kernel-time savings convert to wall savings only if the work is serialised; the prize is a ceiling, not a promise.",
        "",
        "PASS COUNTS: FIX=12 prefill passes; REFERENCE=10 passes. The old FIX table used 10 and is preserved in terminal-original.md and results-original.json.",
        "",
        "## Cloudy figures beside the old void table and tracked CSV re-read",
        "",
        "| leg | class | old void | Cloudy ruling | tracked CSV re-read |",
        "|---|---|---|---|---|",
    ]
    for row in comparison:
        csv_text = (
            f"launches={row['tracked_csv']['launches']}; "
            f"GPU ms/pass={row['tracked_csv']['gpu_ms_per_pass']:.9f}"
        )
        lines.append(
            f"| {row['leg']} | {row['class']} | {row['old_void']} | {row['cloudy']} | {csv_text} |"
        )
    lines += [
        "",
        "AUDIT NOTE: Cloudy's grouped reference matrix figure includes mul_mat_vec_q rows; the exact-name table keeps them separate. The tracked FIX CSV exact-name kernel_sdpav_1pass row is 928 launches and 14.313228 ms total, while Cloudy's ruling preserves 1,301 launches and 33.44 ms total. Both are retained.",
        "",
        "## Machine time",
        "",
        f"SESSION START={timing['session_start']} DONE={timing['session_done']} TOTAL={timing['machine_time_s']} s CAP={timing['cap_s']} s RUNNER_TIMEOUT={timing['runner_timeout']}",
    ]
    for leg in timing["legs"]:
        lines.append(
            f"LEG {leg['leg']} profiled={leg['profiled']} START={leg['start']} DONE={leg['done']}"
        )
    lines += [
        timing["note"],
        "",
        "## Exact kernel-name table",
        "",
        "| leg | kernel name | launches | passes | launches/pass | GPU ms total | GPU ms/pass | ms/launch | VGPR | LDS B | workgroup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for leg in ("fix", "reference"):
        for row in legs[leg]:
            name = row["kernel_name"].replace("|", "\\|")
            lines.append(
                f"| {leg} | {name} | {row['launches']} | {row['passes']} | {row['launches_per_pass']:.6f} | {row['gpu_ms_total']:.9f} | {row['gpu_ms_per_pass']:.9f} | {row['ms_per_launch']:.9f} | {','.join(row['vgpr'])} | {','.join(row['lds_block_size'])} | {','.join(row['workgroup'])} |"
            )
    lines += [
        "",
        "PERCENTAGE=NONE WALL_SENTENCE=NONE PR_CHANGE=NONE BUILD=NONE DECODE_FROZEN=true",
        "",
    ]
    (ROOT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": corrected["status"],
                "kernel_rows": sum(len(v) for v in legs.values()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
