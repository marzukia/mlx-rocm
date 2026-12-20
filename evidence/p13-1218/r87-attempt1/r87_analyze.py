#!/usr/bin/env python3
import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
PROFILER_MD5 = "132cb6a860aa84f0457251da97f6aa73"
FIX_MD5 = "6552c32444b5a7a4edced958511af1e9"
SERVER_MD5 = "3c1f5c632b780f3ec521526ed8a96f6b"
GGUF_MD5 = "638ab78d9a60d636c768b0f0dbf9dcf7"


def load(path):
    return json.loads(Path(path).read_text())


def r70_records(path):
    payload = load(path)
    return [
        row
        for row in payload.get("reps", [])
        if not row.get("cold")
        and not row.get("error")
        and isinstance(row.get("start_ns"), int)
        and isinstance(row.get("end_ns"), int)
        and isinstance(row.get("wall_ms"), (int, float))
    ]


def client_records(path):
    payload = load(path)
    offset = time.time_ns() - time.monotonic_ns()
    records = []
    for original in payload.get("records", []):
        if not (
            not original.get("warmup")
            and original.get("prompt_n") == 978
            and isinstance(original.get("start_ns"), int)
            and isinstance(original.get("end_ns"), int)
            and isinstance(original.get("http_wall_ms"), (int, float))
        ):
            continue
        row = dict(original)
        if row["start_ns"] > 10**18:
            row["start_ns"] -= offset
            row["end_ns"] -= offset
            row["timestamp_basis"] = "epoch_to_monotonic"
        records.append(row)
    return records


def family(name):
    n = name.lower()
    if any(x in n for x in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if "cijk" in n:
        return "cijk_dequant_rocblas"
    if "qmm_wmma_dense" in n:
        return "qmm_wmma_dense"
    if "qmv_wide" in n:
        return "qmv_wide_decode"
    if "gemv_single" in n:
        return "gemv_single_decode"
    if any(x in n for x in ("dequant", "copy", "slice", "gather", "staging")):
        return "dequant_staging"
    if any(x in n for x in ("qmm", "qmv", "gemm", "matmul", "gemv", "rocblas", "ggml")):
        return "matrix_other"
    return "other"


def broad(name):
    if name == "attention":
        return "attention"
    if name == "dequant_staging":
        return "dequant_staging"
    if name in (
        "cijk_dequant_rocblas",
        "qmm_wmma_dense",
        "qmv_wide_decode",
        "gemv_single_decode",
        "matrix_other",
    ):
        return "matrix_dense"
    return "other"


def trace_paths(directory):
    return sorted(directory.rglob("*_kernel_trace.csv"))


def trace_rows(path):
    rows = []
    with path.open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") == "KERNEL_DISPATCH":
                rows.append(row)
    return rows


def analyze_trace(paths, records):
    if len(paths) != 1:
        return {"error": f"trace_csv_count={len(paths)}"}, []
    rows = trace_rows(paths[0])
    per_record = []
    for record in records:
        start = record["start_ns"]
        end = record["end_ns"]
        families = defaultdict(lambda: [0, 0])
        for row in rows:
            row_start = int(row["Start_Timestamp"])
            if not start <= row_start <= end:
                continue
            duration = max(0, int(row["End_Timestamp"]) - row_start) / 1e6
            name = family(row.get("Kernel_Name") or "(unnamed)")
            families[name][0] += 1
            families[name][1] += duration
        wall = record.get("wall_ms", record.get("http_wall_ms"))
        total = sum(value[1] for value in families.values())
        per_record.append(
            {
                "index": record.get("rep", record.get("index")),
                "wall_ms": wall,
                "gpu_total_ms": total,
                "coverage_ratio": total / wall if wall else None,
                "families": [
                    {
                        "family": name,
                        "launches": value[0],
                        "gpu_ms": value[1],
                        "broad_class": broad(name),
                    }
                    for name, value in sorted(families.items())
                ],
            }
        )
    return {
        "csv": str(paths[0]),
        "raw_kernel_rows": len(rows),
        "per_record": per_record,
    }, per_record


def pair_present(left, right, key):
    left_keys = [row.get(key) for row in left]
    right_keys = [row.get(key) for row in right]
    return (
        len(left_keys) == len(right_keys)
        and left_keys == right_keys
        and bool(left_keys)
    )


def gate_for(name, trace_result, profiled, unprofiled, key, provenance, session_text):
    if "error" in trace_result:
        return {"status": "FAIL", "reason": trace_result["error"]}, None
    per_record = trace_result["per_record"]
    if not per_record:
        return {"status": "FAIL", "reason": "no_selected_records"}, None
    ratios = [
        row["coverage_ratio"] for row in per_record if row["coverage_ratio"] is not None
    ]
    coverage = statistics.median(ratios) if ratios else None
    pair = pair_present(unprofiled, profiled, key)
    gate = {
        "support_banner": "rocprofv3" in session_text.lower(),
        "resolved_profiler_path": provenance["profiler_path"],
        "profiler_md5": provenance["profiler_md5"] == PROFILER_MD5,
        "nonzero_kernel_rows": trace_result["raw_kernel_rows"] > 0,
        "coverage_ok": coverage is not None and 0.85 <= coverage <= 1.0,
        "unprofiled_wall_pair_present": pair,
        "fix_wheel_md5": (
            provenance.get("fix_wheel_md5") == FIX_MD5 if name == "fix" else True
        ),
        "reference_server_md5": (
            provenance.get("reference_server_md5") == SERVER_MD5
            if name == "reference"
            else True
        ),
        "gguf_md5": (
            provenance.get("gguf_md5") == GGUF_MD5 if name == "reference" else True
        ),
    }
    passed = (
        all(gate.values())
        if name != "fix"
        else all(
            value
            for key, value in gate.items()
            if key not in ("reference_server_md5", "gguf_md5")
        )
    )
    if name == "reference":
        passed = all(
            value for key, value in gate.items() if key not in ("fix_wheel_md5",)
        )
    result = {
        "status": "PASS" if passed else "FAIL",
        "checks": gate,
        "coverage_ratio_median": coverage,
        "raw_kernel_rows": trace_result["raw_kernel_rows"],
    }
    return result, per_record


def aggregate(per_record):
    series = defaultdict(list)
    broad_series = defaultdict(list)
    for record in per_record:
        for row in record["families"]:
            series[row["family"]].append((row["launches"], row["gpu_ms"]))
            broad_series[row["broad_class"]].append((row["launches"], row["gpu_ms"]))
    return {
        "families": [
            {
                "family": name,
                "launches_per_rep": statistics.median(value[0] for value in values),
                "gpu_ms_per_rep": statistics.median(value[1] for value in values),
            }
            for name, values in sorted(series.items())
        ],
        "broad_classes": [
            {
                "class": name,
                "launches_per_rep": statistics.median(value[0] for value in values),
                "gpu_ms_per_rep": statistics.median(value[1] for value in values),
            }
            for name, values in sorted(broad_series.items())
        ],
    }


def board_classes():
    path = ROOT / "board-r55-analysis.json"
    if not path.exists():
        repo = Path(os.environ.get("R87_REPO", "$HOME/r72-packed-read-v2"))
        path = repo / "evidence/p13-1218/r55-phi4/analysis.json"
    if not path.exists():
        path = ROOT.parent / "r55-phi4" / "analysis.json"
    data = load(path)
    values = defaultdict(list)
    for record in data["faces"]["phi4-mini"]["per_rep"]:
        total = sum(row["gpu_ms"] for row in record["kernel_rows"])
        for row in record["kernel_rows"]:
            values[row["class"]].append((row["gpu_ms"], total))
    result = {}
    for name, rows in values.items():
        result[name] = {
            "gpu_ms": statistics.median(row[0] for row in rows),
            "share": statistics.median(row[0] / row[1] for row in rows if row[1]),
        }
    return result


def partition_read(fix_per_record):
    board = board_classes()
    fix = defaultdict(list)
    for record in fix_per_record:
        total = record["gpu_total_ms"]
        for row in record["families"]:
            fix[row["broad_class"]].append((row["gpu_ms"], total))
    deltas = {}
    for name, board_row in board.items():
        rows = fix.get(name, [])
        if not rows or not board_row["share"]:
            continue
        fix_share = statistics.median(row[0] / row[1] for row in rows if row[1])
        deltas[name] = abs(fix_share - board_row["share"]) / board_row["share"]
    within = bool(deltas) and all(value <= 0.15 for value in deltas.values())
    return within, deltas


def main():
    provenance = load(ROOT / "provenance.json")
    session_text = (ROOT / "session.log").read_text(errors="replace")
    fix_unprofiled = r70_records(ROOT / "raw/fix-unprofiled/phi4-mini-unprofiled.json")
    fix_profiled = r70_records(ROOT / "raw/fix-profiled/phi4-mini-unprofiled.json")
    ref_unprofiled = client_records(ROOT / "raw/reference-unprofiled.json")
    ref_profiled = client_records(ROOT / "raw/reference-profiled.json")
    fix_trace, fix_per = analyze_trace(trace_paths(ROOT / "trace-fix"), fix_profiled)
    ref_trace, ref_per = analyze_trace(
        trace_paths(ROOT / "trace-reference"), ref_profiled
    )
    fix_gate, fix_per = gate_for(
        "fix", fix_trace, fix_profiled, fix_unprofiled, "rep", provenance, session_text
    )
    ref_gate, ref_per = gate_for(
        "reference",
        ref_trace,
        ref_profiled,
        ref_unprofiled,
        "index",
        provenance,
        session_text,
    )
    passed = fix_gate["status"] == "PASS" and ref_gate["status"] == "PASS"
    result = {
        "status": "R87_PROFILED_LEGS_COMPLETE" if passed else "R87_GATE_FAIL",
        "partition_withheld": not passed,
        "fix_gate": fix_gate,
        "reference_gate": ref_gate,
        "fix": aggregate(fix_per) if passed else None,
        "reference": aggregate(ref_per) if passed else None,
        "unprofiled_wall_pairs": {
            "fix": pair_present(fix_unprofiled, fix_profiled, "rep"),
            "reference": pair_present(ref_unprofiled, ref_profiled, "index"),
        },
        "reads": {},
    }
    if passed:
        within, deltas = partition_read(fix_per)
        result["reads"]["i_fix_partition_within_15_percent"] = {
            "status": "FIRED" if within else "NOT_FIRED",
            "relative_share_deltas": deltas,
            "action": (
                "BOARD_SETTLED_ATTENTION_TARGET_ONE_REST_TARGET_TWO_R79_GO_CEILING_38.81"
                if within
                else "BOARD_NOT_SETTLED"
            ),
        }
        attention_values = [
            row["gpu_ms"]
            for record in ref_per
            for row in record["families"]
            if row["broad_class"] == "attention"
        ]
        attention_ms = statistics.median(attention_values) if attention_values else None
        result["reference_attention_gpu_ms_per_rep"] = attention_ms
        if attention_ms is not None and attention_ms >= 20:
            result["reads"]["ii_reference_attention_at_least_20_ms"] = {
                "status": "FIRED",
                "action": "REST_BUCKET_TARGET_ONE_ATTENTION_DEPRIORITISED",
            }
        elif attention_ms is not None and attention_ms <= 10:
            result["reads"]["iii_reference_attention_at_most_10_ms"] = {
                "status": "FIRED",
                "action": "ATTENTION_TARGET_ONE_CONFIRMED",
            }
        else:
            result["reads"]["ii_iii"] = {
                "status": "NO_REGISTERED_READ",
                "action": "NO_BUILD_UNTIL_CLOUDY_RULES",
            }
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        f"STATUS: {result['status']}",
        f"PARTITION_WITHHELD={result['partition_withheld']}",
    ]
    lines.append(
        f"FIX_PROFILER_GATE={fix_gate['status']} REFERENCE_PROFILER_GATE={ref_gate['status']}"
    )
    lines.append(
        f"UNPROFILED_WALL_PAIR_FIX={result['unprofiled_wall_pairs']['fix']} UNPROFILED_WALL_PAIR_REFERENCE={result['unprofiled_wall_pairs']['reference']}"
    )
    if passed:
        for leg in ("fix", "reference"):
            for row in result[leg]["families"]:
                lines.append(
                    f"{leg.upper()}_FAMILY family={row['family']} launches_per_rep={row['launches_per_rep']} gpu_ms_per_rep={row['gpu_ms_per_rep']}"
                )
        for name, read in result["reads"].items():
            lines.append(
                f"READ {name} status={read['status']} action={read.get('action', '')}"
            )
    else:
        lines.append(
            "READ_I=NOT_EVALUABLE READ_II=NOT_EVALUABLE READ_III=NOT_EVALUABLE"
        )
    lines.append(
        "PERCENTAGE=NONE WALL_SENTENCE=NONE PR_CHANGE=NONE BUILD=NONE DECODE_FROZEN=true"
    )
    (ROOT / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "fix_gate": fix_gate["status"],
                "reference_gate": ref_gate["status"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
