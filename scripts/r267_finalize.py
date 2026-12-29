#!/usr/bin/env python3
"""Finalize R267 build-term evidence without computing percentages."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = ["p1", "p2", "p3", "p4"]


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sem(values):
    return (
        statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    )


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r267_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    elapsed_match = re.search(r"R267-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    rows = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {})
        walls = steady.get("walls_ms", []) or []
        rc_match = re.search(r"R267-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        rows[pid] = {
            "pid": pid,
            "data": data,
            "walls": walls,
            "median": steady.get("median_ms"),
            "sem": sem(walls),
            "rc": rc_match.group(1) if rc_match else "missing",
            "complete": bool(data.get("complete")),
            "wheel": data.get("wheel_so_md5", "missing"),
            "generate": data.get("generate_py_md5", "missing"),
            "release": data.get("release_knob", "missing"),
            "gen_tokens": data.get("gen_tokens", "missing"),
            "evictions": data.get("evictions", []),
            "cache_peak": max(
                (
                    r.get("cache_peak")
                    for r in data.get("reps", [])
                    if isinstance(r.get("cache_peak"), int)
                ),
                default=None,
            ),
        }
    lines = [
        "# R267 build-term terminal",
        "",
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r267.md")
        + "; release=0 on both builds; gen_tokens=0; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=reading-board wrapper; WINDOW=steady repetitions 1-9; no percentage computed.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        lines.append(
            "PROCESS pid={} wheel_so_md5={} generate_py_md5={} release={} gen_tokens={} plateau_ms={} sem_ms={} evictions={} cache_peak_bytes={} rc={}.".format(
                pid,
                row["wheel"],
                row["generate"],
                row["release"],
                row["gen_tokens"],
                fmt(row["median"]),
                fmt(row["sem"]),
                json.dumps(row["evictions"], separators=(",", ":")),
                row["cache_peak"] if row["cache_peak"] is not None else "missing",
                row["rc"],
            )
        )
    candidate_walls = rows["p1"]["walls"] + rows["p3"]["walls"]
    board_walls = rows["p2"]["walls"] + rows["p4"]["walls"]
    complete = all(
        rows[pid]["complete"] and len(rows[pid]["walls"]) == 9 for pid in PIDS
    )
    candidate_median = statistics.median(candidate_walls) if candidate_walls else None
    board_median = statistics.median(board_walls) if board_walls else None
    candidate_sem = sem(candidate_walls)
    board_sem = sem(board_walls)
    combined = (
        math.sqrt(candidate_sem * candidate_sem + board_sem * board_sem)
        if candidate_sem is not None and board_sem is not None
        else None
    )
    contrast = (
        candidate_median - board_median
        if candidate_median is not None and board_median is not None
        else None
    )
    claimed = (
        complete
        and contrast is not None
        and combined is not None
        and abs(contrast) > 3 * combined
    )
    status = "CLAIMED" if claimed else "UNRESOLVED"
    lines.append(
        f"BUILD_CONTRAST candidate_median_ms={fmt(candidate_median)} board_median_ms={fmt(board_median)} contrast_ms={fmt(contrast)} candidate_sem_ms={fmt(candidate_sem)} board_sem_ms={fmt(board_sem)} combined_sem_ms={fmt(combined)} three_sem_ms={fmt(3 * combined if combined is not None else None)} status={status}."
    )
    lines.append(
        f"TERMINAL run_rc={run_rc or (0 if claimed else 2)}; milliseconds_primary=true; percentages=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "status": status,
        "active_card_elapsed_s": elapsed,
        "candidate_median_ms": candidate_median,
        "board_median_ms": board_median,
        "contrast_ms": contrast,
        "candidate_sem_ms": candidate_sem,
        "board_sem_ms": board_sem,
        "combined_sem_ms": combined,
        "complete": complete,
        "processes": rows,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, default=str) + "\n"
    )
    effective_rc = run_rc or (0 if claimed else 2)
    print(f"R267-FINALIZE status={status} run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
