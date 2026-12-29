#!/usr/bin/env python3
"""Finalize the R270 resident-process control without percentages."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
EXPECTED_RELEASE = {"p1": "1", "p2": "0", "p3": "0", "p4": "1", "p5": "1", "p6": "0"}
OLD_PIDS = ["p1", "p4", "p5"]
FIXED_PIDS = ["p2", "p3", "p6"]
CLEAN_OLD_MEDIAN_MS = 139.2872
CLEAN_FIXED_MEDIAN_MS = 132.5972
REPRO_BAND_MS = 4.03


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sem(values):
    return statistics.stdev(values) / (len(values) ** 0.5) if len(values) > 1 else None


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r270_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    snapshots = []
    for line in session.splitlines():
        if line.startswith("R269-HOLDER-SNAPSHOT "):
            try:
                snapshots.append(json.loads(line.split(" ", 1)[1]))
            except json.JSONDecodeError:
                pass
    resident_match = re.search(
        r"R270-RESIDENT-START pid=(\d+) venv=(\S+) script=(\S+) bytes=(\d+) start_iso=(\S+)",
        session,
    )
    resident_stop = re.search(r"R270-RESIDENT-STOP pid=(\d+) stop_iso=(\S+)", session)
    resident = None
    if resident_match:
        resident = {
            "pid": int(resident_match.group(1)),
            "venv": resident_match.group(2),
            "script": resident_match.group(3),
            "requested_bytes": int(resident_match.group(4)),
            "start_iso": resident_match.group(5),
            "stop_iso": resident_stop.group(2) if resident_stop else None,
        }
    rows = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {}) or {}
        reps = data.get("reps", []) or []
        rc_match = re.search(r"R269-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        rc = rc_match.group(1) if rc_match else "missing"
        complete = (
            len(reps) == 10
            and not any("error" in record for record in reps)
            and rc == "0"
            and bool(data.get("valid"))
        )
        rows[pid] = {
            "pid": pid,
            "data": data,
            "reps": reps,
            "walls": steady.get("walls_ms", []) or [],
            "median": steady.get("median_ms"),
            "spread": steady.get("spread_ms"),
            "release": data.get("release_knob", "missing"),
            "gen8_sha": data.get("gen8_sha", "missing"),
            "wheel": data.get("wheel_so_md5", "missing"),
            "prompt_tokens": data.get("prompt_tokens", "missing"),
            "rc": rc,
            "complete": complete,
        }
    old_medians = [
        rows[pid]["median"]
        for pid in OLD_PIDS
        if isinstance(rows[pid]["median"], (int, float))
    ]
    fixed_medians = [
        rows[pid]["median"]
        for pid in FIXED_PIDS
        if isinstance(rows[pid]["median"], (int, float))
    ]
    old_median = statistics.median(old_medians) if old_medians else None
    fixed_median = statistics.median(fixed_medians) if fixed_medians else None
    old_pooled_walls = [wall for pid in OLD_PIDS for wall in rows[pid]["walls"]]
    fixed_pooled_walls = [wall for pid in FIXED_PIDS for wall in rows[pid]["walls"]]
    old_pooled = statistics.median(old_pooled_walls) if old_pooled_walls else None
    fixed_pooled = statistics.median(fixed_pooled_walls) if fixed_pooled_walls else None
    old_delta = old_median - CLEAN_OLD_MEDIAN_MS if old_median is not None else None
    fixed_delta = (
        fixed_median - CLEAN_FIXED_MEDIAN_MS if fixed_median is not None else None
    )
    if (
        old_median is not None
        and fixed_median is not None
        and old_median >= 146.0
        and abs(fixed_delta) <= REPRO_BAND_MS
    ):
        read = "SENSITIVITY_CAUSED"
    elif old_median is not None and abs(old_delta) <= REPRO_BAND_MS:
        read = "SESSION_DRIFT"
    else:
        read = "UNRESOLVED"
    complete = all(
        rows[pid]["complete"] and rows[pid]["release"] == EXPECTED_RELEASE[pid]
        for pid in PIDS
    )
    digests = sorted({row["gen8_sha"] for row in rows.values() if row["complete"]})
    identity_ok = (
        complete
        and len(digests) == 1
        and bool(digests[0])
        and digests[0] != hashlib.sha256(b"").hexdigest()
    )
    before = next(
        (snapshot for snapshot in snapshots if snapshot.get("phase") == "phase=before"),
        {},
    )
    after_teardown = next(
        (
            snapshot
            for snapshot in snapshots
            if snapshot.get("phase") == "phase=after_teardown"
        ),
        {},
    )
    resident_pid = resident["pid"] if resident else None
    resident_present = any(
        holder.get("pid") == resident_pid for holder in before.get("holders", [])
    )
    teardown_clear = bool(after_teardown) and not after_teardown.get("holders")
    resident_ok = bool(
        resident and resident_stop and resident_present and teardown_clear
    )
    status = read if complete and identity_ok and resident_ok else "INSTRUMENT_FINDING"
    elapsed_match = re.search(r"R269-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    provenance = [
        line
        for line in session.splitlines()
        if line.startswith(("R269-HOST ", "R269-DEVICE ", "R269-DEVICE-CHECKSUM "))
    ]
    lines = ["# R270 resident-process control terminal", ""] + provenance
    lines += [
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r270.md")
        + "; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,0,0,1,1,0; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=R269 identity_run graded window; WINDOW=ten repetitions with cold excluded; percentages=not_computed.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        lines.append(
            "PROCESS pid={} arm={} release={} wheel_so_md5={} prompt_tokens={} median_ms={} spread_ms={} output_digest={} complete_process={} valid={} rc={}.".format(
                pid,
                "OLD" if pid in OLD_PIDS else "FIXED",
                row["release"],
                row["wheel"],
                row["prompt_tokens"],
                fmt(row["median"]),
                fmt(row["spread"]),
                row["gen8_sha"],
                str(row["complete"]).lower(),
                str(bool(row["data"].get("valid"))).lower(),
                row["rc"],
            )
        )
    lines.append(
        f"R270-READ clean_old_median_ms={CLEAN_OLD_MEDIAN_MS:.6f} old_median_ms={fmt(old_median)} old_delta_ms={fmt(old_delta)} old_pooled_median_ms={fmt(old_pooled)} clean_fixed_median_ms={CLEAN_FIXED_MEDIAN_MS:.6f} fixed_median_ms={fmt(fixed_median)} fixed_delta_ms={fmt(fixed_delta)} fixed_pooled_median_ms={fmt(fixed_pooled)} reproduction_band_ms={REPRO_BAND_MS:.6f} read={read} status={status}."
    )
    lines.append(
        "R270-RESIDENT "
        + json.dumps(resident, separators=(",", ":"), sort_keys=True)
        + "."
    )
    lines.append(
        "R270-HOLDER resident_present={} after_teardown_clear={} snapshots={}.".format(
            str(resident_present).lower(),
            str(teardown_clear).lower(),
            json.dumps(snapshots, separators=(",", ":"), sort_keys=True),
        )
    )
    lines.append(
        "IDENTITY status={} digests={}.".format(
            "PASS" if identity_ok else "FAIL",
            json.dumps(digests, separators=(",", ":")),
        )
    )
    effective_rc = run_rc or (0 if status != "INSTRUMENT_FINDING" else 2)
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "status": status,
        "read": read,
        "active_card_elapsed_s": elapsed,
        "clean_old_median_ms": CLEAN_OLD_MEDIAN_MS,
        "old_median_of_process_medians_ms": old_median,
        "old_pooled_median_ms": old_pooled,
        "old_delta_ms": old_delta,
        "clean_fixed_median_ms": CLEAN_FIXED_MEDIAN_MS,
        "fixed_median_of_process_medians_ms": fixed_median,
        "fixed_pooled_median_ms": fixed_pooled,
        "fixed_delta_ms": fixed_delta,
        "reproduction_band_ms": REPRO_BAND_MS,
        "complete": complete,
        "identity_status": "PASS" if identity_ok else "FAIL",
        "resident": resident,
        "resident_present": resident_present,
        "after_teardown_clear": teardown_clear,
        "holder_snapshots": snapshots,
        "processes": rows,
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, default=str) + "\n"
    )
    print(f"R270-FINALIZE status={status} read={read} run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
