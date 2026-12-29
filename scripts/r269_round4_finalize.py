#!/usr/bin/env python3
"""Finalize R269 ROUND 4 volatile-arm reproducibility."""

import hashlib
import inspect
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = ["p1", "p2", "p3"]
REFERENCE_MEDIAN_MS = 140.4289
REFERENCE_THREE_SIGMA_MS = 4.03
UNTREATED_SEM_MS = 0.7048
UNTREATED_MEDIAN_MS = 140.4289
ROUND2_UNTREATED_MEDIAN_MS = 132.394266
ROUND2_UNTREATED_SEM_MS = 0.433845590150458


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sem(values):
    return (
        statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    )


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def identity_gate(rows, complete):
    digests = sorted({row["gen8_sha"] for row in rows.values()})
    return (
        complete
        and len(digests) == 1
        and bool(digests[0])
        and digests[0] != hashlib.sha256(b"").hexdigest()
    )


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r269_round4_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    provenance = list(
        dict.fromkeys(
            line
            for line in session.splitlines()
            if line.startswith(("R269-HOST ", "R269-DEVICE ", "R269-DEVICE-CHECKSUM "))
        )
    )
    holder_snapshots = []
    for line in session.splitlines():
        if line.startswith("R269-HOLDER-SNAPSHOT "):
            try:
                holder_snapshots.append(json.loads(line.split(" ", 1)[1]))
            except json.JSONDecodeError:
                pass
    holder_status = "MISSING"
    holder_named = False
    drift_bytes = None
    drift_threshold_bytes = None
    round2_untreated_threshold_bytes = None
    card_total = None
    threshold_source_line = next(
        (
            line_number
            for line_number, line in enumerate(
                Path(__file__).read_text().splitlines(), 1
            )
            if "drift_threshold_bytes = card_total *" in line
        ),
        "missing",
    )
    if len(holder_snapshots) >= 2:
        before = holder_snapshots[0]
        after = holder_snapshots[-1]
        holder_named = any(snapshot.get("holders") for snapshot in holder_snapshots)
        before_used = before.get("vram_used_bytes")
        after_used = after.get("vram_used_bytes")
        card_total = after.get("vram_total_bytes")
        if before_used is not None and after_used is not None:
            drift_bytes = abs(after_used - before_used)
        if card_total is not None:
            drift_threshold_bytes = card_total * (
                3 * UNTREATED_SEM_MS / UNTREATED_MEDIAN_MS
            )
            round2_untreated_threshold_bytes = card_total * (
                3 * ROUND2_UNTREATED_SEM_MS / ROUND2_UNTREATED_MEDIAN_MS
            )
        if holder_named:
            holder_status = "CONTAMINATED"
        elif drift_bytes is None or drift_threshold_bytes is None:
            holder_status = "MISSING"
        else:
            holder_status = (
                "CONTAMINATED" if drift_bytes > drift_threshold_bytes else "CLEAR"
            )
    elapsed_match = re.search(r"R269-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    rows = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {}) or {}
        walls = steady.get("walls_ms", []) or []
        reps = data.get("reps", []) or []
        rc_match = re.search(r"R269-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        complete_process = len(reps) == 10 and not any(
            "error" in record for record in reps
        )
        death_rep = next(
            (record.get("rep") for record in reps if "error" in record), None
        )
        rows[pid] = {
            "pid": pid,
            "data": data,
            "walls": walls,
            "reps": reps,
            "complete_process": complete_process,
            "death_rep": death_rep,
            "median": steady.get("median_ms"),
            "spread": steady.get("spread_ms"),
            "release": data.get("release_knob", "missing"),
            "wheel": data.get("wheel_so_md5", "missing"),
            "generate": data.get("generate_py_md5", "missing"),
            "cache": data.get("cache_py_md5", "missing"),
            "region": "{}:{}".format(
                data.get("region_file", "missing"), data.get("region_line", "missing")
            ),
            "knob": "{}:{}".format(
                data.get("knob_file", "missing"), data.get("knob_line", "missing")
            ),
            "prompt_tokens": data.get("prompt_tokens", "missing"),
            "gen8_sha": data.get("gen8_sha", "missing"),
            "valid": bool(data.get("valid")),
            "rc": rc_match.group(1) if rc_match else "missing",
        }
    lines = ["# R269 ROUND 4 volatile-arm reproducibility terminal", ""] + provenance
    lines += [
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r269-round4.md")
        + "; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,1,1; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=identity_run graded window; WINDOW=ten repetitions with cold excluded; percentages=not_computed.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        lines.append(
            "PROCESS pid={} wheel_so_md5={} generate_py_md5={} cache_py_md5={} release={} region={} knob={} prompt_tokens={} median_ms={} spread_ms={} output_digest={} complete_process={} death_rep={} valid={} rc={}.".format(
                pid,
                row["wheel"],
                row["generate"],
                row["cache"],
                row["release"],
                row["region"],
                row["knob"],
                row["prompt_tokens"],
                fmt(row["median"]),
                fmt(row["spread"]),
                row["gen8_sha"],
                str(row["complete_process"]).lower(),
                row["death_rep"],
                str(row["valid"]).lower(),
                row["rc"],
            )
        )
        for record in row["reps"]:
            lines.append(
                "REP pid={} rep={} wall_ms={} free_before_bytes={} free_after_bytes={} allocation_failures_delta={} allocation_failures_total={} active_cache_peak_bytes={} reclaimed_bytes={} error={}.".format(
                    pid,
                    record.get("rep", "missing"),
                    fmt(record.get("wall_ms")),
                    record.get("free_card_memory_before_bytes", "missing"),
                    record.get("free_card_memory_after_bytes", "missing"),
                    record.get("allocation_failures_delta", "missing"),
                    record.get("allocation_failures_after", "missing"),
                    record.get("active_cache_peak_bytes", "missing"),
                    record.get("cache_reclaimed_bytes", "missing"),
                    json.dumps(record.get("error", ""), separators=(",", ":")),
                )
            )
    medians = [
        rows[pid]["median"]
        for pid in PIDS
        if isinstance(rows[pid]["median"], (int, float))
    ]
    walls = [wall for pid in PIDS for wall in rows[pid]["walls"]]
    median_of_medians = statistics.median(medians) if medians else None
    pooled_median = statistics.median(walls) if walls else None
    between_sem = sem(medians)
    delta = (
        median_of_medians - REFERENCE_MEDIAN_MS
        if median_of_medians is not None
        else None
    )
    within_band = delta is not None and abs(delta) <= REFERENCE_THREE_SIGMA_MS
    read = "STATE_EFFECT_CONFIRMED" if within_band else "VOLATILE_RUN_TO_RUN"
    complete = all(
        rows[pid]["valid"]
        and rows[pid]["complete_process"]
        and len(rows[pid]["walls"]) == 9
        and rows[pid]["release"] == "1"
        for pid in PIDS
    )
    identity_ok = identity_gate(rows, complete)
    if holder_status != "CLEAR" or not complete or not identity_ok:
        status = "INSTRUMENT_FINDING"
    else:
        status = read
    (
        json.dumps(holder_snapshots[0].get("holders", []), separators=(",", ":"))
        if holder_snapshots and status == "INSTRUMENT_FINDING"
        else "none"
    )
    lines.append(
        f"REPRODUCIBILITY reference_median_ms={REFERENCE_MEDIAN_MS:.6f} reference_three_sigma_ms={REFERENCE_THREE_SIGMA_MS:.6f} round4_median_ms={fmt(median_of_medians)} delta_ms={fmt(delta)} within_band={str(within_band).lower()} read={read}."
    )
    lines.append(
        f"CONTAMINATION_GUARD holder_named={str(holder_named).lower()} drift_bytes={drift_bytes} drift_threshold_bytes={drift_threshold_bytes} threshold_basis=3*0.7048ms/140.4289ms*card_total status={holder_status}."
    )
    lines.append(
        f"CONTAMINATION_DERIVATION file=scripts/r269_round4_finalize.py line={threshold_source_line} inputs=launch:RULING-4406:sem_ms={UNTREATED_SEM_MS},median_ms={UNTREATED_MEDIAN_MS};round2_bank:evidence/p13-1218/r269-round2/:untreated_arm=OFF:pids=p2,p3,p6:median_ms={ROUND2_UNTREATED_MEDIAN_MS},sem_ms={ROUND2_UNTREATED_SEM_MS};card_total_bytes={card_total};multiplier=3;launch_arithmetic=card_total_bytes*(3*{UNTREATED_SEM_MS}/{UNTREATED_MEDIAN_MS})={drift_threshold_bytes};round2_untreated_arithmetic=card_total_bytes*(3*{ROUND2_UNTREATED_SEM_MS}/{ROUND2_UNTREATED_MEDIAN_MS})={round2_untreated_threshold_bytes};threshold_at_launch_unchanged=true."
    )
    lines.append(
        "HOLDER_SNAPSHOTS {}.".format(
            json.dumps(holder_snapshots, separators=(",", ":"))
        )
    )
    identity_line = inspect.getsourcelines(identity_gate)[1]
    identity_source = inspect.getsource(identity_gate).strip().replace("\n", " ")
    lines.append(
        "IDENTITY_GATE file=scripts/r269_round4_finalize.py line=%d source=%s"  # noqa: UP031
        % (identity_line, identity_source)
    )
    lines.append(
        "IDENTITY status={} digests={}.".format(
            "PASS" if identity_ok else "FAIL",
            json.dumps(
                sorted({row["gen8_sha"] for row in rows.values()}),
                separators=(",", ":"),
            ),
        )
    )
    effective_rc = run_rc or (
        0 if status in {"STATE_EFFECT_CONFIRMED", "VOLATILE_RUN_TO_RUN"} else 2
    )
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "status": status,
        "read": read,
        "reference_median_ms": REFERENCE_MEDIAN_MS,
        "reference_three_sigma_ms": REFERENCE_THREE_SIGMA_MS,
        "round4_median_of_medians_ms": median_of_medians,
        "round4_pooled_median_ms": pooled_median,
        "between_process_sem_ms": between_sem,
        "delta_ms": delta,
        "within_band": within_band,
        "holder_status": holder_status,
        "holder_named": holder_named,
        "drift_bytes": drift_bytes,
        "drift_threshold_bytes": drift_threshold_bytes,
        "contamination_derivation": {
            "file": "scripts/r269_round4_finalize.py",
            "line": threshold_source_line,
            "card_total_bytes": card_total,
            "multiplier": 3,
            "launch_inputs": {
                "source": "RULING-4406",
                "sem_ms": UNTREATED_SEM_MS,
                "median_ms": UNTREATED_MEDIAN_MS,
            },
            "round2_untreated_inputs": {
                "source": "evidence/p13-1218/r269-round2/",
                "arm": "OFF",
                "pids": ["p2", "p3", "p6"],
                "median_ms": ROUND2_UNTREATED_MEDIAN_MS,
                "sem_ms": ROUND2_UNTREATED_SEM_MS,
            },
            "launch_threshold_bytes": drift_threshold_bytes,
            "round2_untreated_threshold_bytes": round2_untreated_threshold_bytes,
            "threshold_at_launch_unchanged": True,
        },
        "holder_snapshots": holder_snapshots,
        "active_card_elapsed_s": elapsed,
        "identity_status": "PASS" if identity_ok else "FAIL",
        "complete": complete,
        "processes": rows,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, default=str) + "\n"
    )
    print(
        f"R269-FINALIZE status={status} identity={'PASS' if identity_ok else 'FAIL'} run_rc={effective_rc}"
    )
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
