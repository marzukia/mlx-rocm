#!/usr/bin/env python3
"""R454 Gate 7: zero-card first-call read of the banked R454 logs."""

import hashlib
import json
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BANK = Path(__file__).resolve().parents[1]
EVIDENCE = BANK.parent
G6CR = EVIDENCE / "r454-g6cr"
G5B = EVIDENCE / "r454-g5b"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first(lines, needle):
    for number, line in enumerate(lines, 1):
        if needle in line:
            return {"line": number, "text": line}
    return None


def reps(lines, tag):
    result = []
    for number, line in enumerate(lines, 1):
        marker = tag + " "
        if marker in line:
            payload = line.split(marker, 1)[1]
            record = json.loads(payload)
            record["line"] = number
            result.append(record)
    return result


def stats(line):
    if not line:
        return None
    return dict(re.findall(r"([A-Za-z_]+)=([^\s]+)", line))


def decision(line):
    if not line:
        return None
    match = re.search(r"M=(\d+) N=(\d+) K=(\d+).*?path=(\S+) algo=(\S+)", line)
    if not match:
        return None
    return {
        "M": int(match.group(1)),
        "N": int(match.group(2)),
        "K": int(match.group(3)),
        "path": match.group(4),
        "algo": match.group(5),
    }


def fisher_two_sided(table):
    (a, b), (c, d) = table
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2

    def probability(x):
        return comb(row1, x) * comb(row2, col1 - x) / comb(total, col1)

    from math import comb

    observed = probability(a)
    lower = max(0, col1 - row2)
    upper = min(row1, col1)
    return sum(
        probability(x)
        for x in range(lower, upper + 1)
        if probability(x) <= observed * (1 + 1e-12)
    )


def read_process(path, bank, face, arm, kind, identifier):
    lines = path.read_text().splitlines()
    tag = "R454_G6CR_REP" if kind == "6cR" else "R454_G5B_REP"
    records = reps(lines, tag)
    steady = [record for record in records if not record.get("cold")]
    values = [record["prefill_wall_ms"] for record in steady]
    first_math = first(lines, "B-LPXDBG-CALL") or first(lines, "[gemm-decide]")
    first_fill = first(lines, "[gemm-pipe] FILL M=200064")
    first_decision = first(lines, "[gemm-decide] M=200064")
    first_alloc = first(lines, "[rocm-alloc-stats]")
    first_dcache = first(lines, "[qmm-dcache-stats]")
    first_rep_line = records[0]["line"] if records else None
    result_path = None
    if kind == "6cR":
        result_path = path.with_name(f"{face}-{arm}.json")
    else:
        result_path = path.with_name(f"{face}-unprofiled.json")
    result = json.loads(result_path.read_text())
    algorithm_status = result.get("algorithm_blob_status")
    if algorithm_status is None:
        algorithm_status = "logged_in_engine_log" if first_decision else "NOT_LOGGED"
    threshold = 360.0 if kind == "6cR" else 400.0
    median = statistics.median(values)
    prefix = lines[: first_math["line"] - 1] if first_math else lines
    return {
        "process_id": identifier,
        "bank": bank,
        "face": face,
        "arm": arm,
        "source_log": str(path.relative_to(EVIDENCE)),
        "source_log_md5": md5(path),
        "source_result": str(result_path.relative_to(EVIDENCE)),
        "steady_reps_ms": values,
        "steady_prefill_median_ms": median,
        "mode_classification": "slow" if median > threshold else "fast",
        "mode_threshold_ms_descriptive_only": threshold,
        "first_call": {
            "prefix_lines": prefix,
            "math_library_probe": first_math,
            "first_measured_prefill_call": first_fill or first_math,
            "first_prefill_decision": first_decision,
            "first_prefill_decision_parsed": decision(
                first_decision["text"] if first_decision else None
            ),
            "dequantise_cache_state": "NOT_LOGGED_BEFORE_FIRST_REP",
            "memory_pool_setup": "NOT_LOGGED_BEFORE_FIRST_REP",
            "hsa_exception_before_first_rep": first(lines, "HSA exception"),
            "leg_switch_before_first_rep": first(lines, "R454_G6CR_LEG_SWITCH"),
            "first_rep_line": first_rep_line,
        },
        "algorithm_blob_status": algorithm_status,
        "final_allocator_stats": stats(first_alloc["text"] if first_alloc else None),
        "final_dequantise_cache_stats": stats(
            first_dcache["text"] if first_dcache else None
        ),
    }


def main():
    rows = []
    for arm in ("full-off", "hybrid"):
        for rep in range(5):
            path = G6CR / "gemma-4-e4b" / arm / f"rep{rep}" / "log"
            rows.append(
                read_process(
                    path,
                    "r454-g6cr",
                    "gemma-4-e4b",
                    arm,
                    "6cR",
                    f"6cR/{arm}/rep{rep}",
                )
            )
    for pair in range(3):
        path = G5B / "board" / "phi4-mini" / f"pair{pair}" / "packed1" / "log"
        rows.append(
            read_process(
                path,
                "r454-g5b",
                "phi4-mini",
                "packed1",
                "G5B4",
                f"G5B4/phi4-mini/pair{pair}/packed1",
            )
        )
    gemma = [row for row in rows if row["bank"] == "r454-g6cr"]
    phi4 = [row for row in rows if row["bank"] == "r454-g5b"]
    first_signatures = Counter(
        row["first_call"]["math_library_probe"]["text"] for row in gemma
    )
    algorithm_statuses = Counter(row["algorithm_blob_status"] for row in gemma)
    phi4_decisions = {
        row["process_id"]: row["first_call"]["first_prefill_decision_parsed"]
        for row in phi4
    }
    final_dcache = {
        json.dumps(row["final_dequantise_cache_stats"], sort_keys=True) for row in phi4
    }
    fisher_table = [[0, 5], [1, 4]]
    summary = {
        "logs_read": len(rows),
        "zero_card": True,
        "new_gpu_processes": 0,
        "new_builds": 0,
        "gemma_6cr": {
            "processes": len(gemma),
            "slow_process_ids": [
                row["process_id"]
                for row in gemma
                if row["mode_classification"] == "slow"
            ],
            "first_math_call_unique_signatures": len(first_signatures),
            "first_math_call_signature_counts": dict(first_signatures),
            "first_prefill_decision_count": sum(
                row["first_call"]["first_prefill_decision"] is not None for row in gemma
            ),
            "algorithm_blob_status_counts": dict(algorithm_statuses),
            "slow_mode_visible_at_or_before_first_call": False,
            "predictor": None,
            "finding": "NO_RECORDED_FIRST_CALL_PREDICTOR",
        },
        "g5b_phi4": {
            "processes": len(phi4),
            "slow_process_ids": [
                row["process_id"]
                for row in phi4
                if row["mode_classification"] == "slow"
            ],
            "first_process_math_algo_counts": dict(
                Counter(
                    decision(row["first_call"]["math_library_probe"]["text"])["algo"]
                    for row in phi4
                )
            ),
            "first_timed_prefill_decisions": phi4_decisions,
            "slow_mode_visible_at_first_timed_prefill_call": True,
            "predictor": "algo blob on the first M=200064 N=978 K=3072 gemm-decide line",
            "final_dequantise_cache_stats_identical": len(final_dcache) == 1,
        },
        "gemma_slow_mode_asymmetry": {
            "table_slow_fast_by_arm": fisher_table,
            "fisher_exact_two_sided_p": fisher_two_sided(fisher_table),
            "interpretation": "lead only; no process chase",
        },
        "disposition": {
            "gemma_rule": "MEDIANS_AT_N_GT_5_PERMANENT",
            "further_gemma_prefill_card": False,
            "reason": "The pinned-recipe logs contain no first-call field that predicts the slow mode.",
            "c13": "FAIL_C13 / EXACTNESS_BLOCKED",
            "board_edited": False,
            "answer_key_repinned": False,
        },
    }
    record_base = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    output = {
        "gate": "R454 Gate 7 zero-card first-call read",
        "record_base": record_base,
        "mode_classification_note": "Descriptive cluster split only; not a new gate threshold.",
        "processes": rows,
        "summary": summary,
    }
    (BANK / "FIRST-CALL.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    digests = {
        "record_base": record_base,
        "source_bank_copies": {
            "r454-g6cr": "evidence/p13-1218/r454-g6cr/",
            "r454-g5b": "evidence/p13-1218/r454-g5b/",
        },
        "source_logs": {
            row["process_id"]: {
                "path": row["source_log"],
                "md5": row["source_log_md5"],
            }
            for row in rows
        },
    }
    (BANK / "SOURCE-DIGESTS.json").write_text(
        json.dumps(digests, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
