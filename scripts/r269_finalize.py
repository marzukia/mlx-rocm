#!/usr/bin/env python3
"""Finalize R269 without percentages or build-comparison sentences."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
EXPECTED_RELEASE = {"p1": "1", "p2": "0", "p3": "0", "p4": "1", "p5": "1", "p6": "0"}


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sem(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def fmt(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "missing"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r269_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    holder_snapshots = []
    for line in session.splitlines():
        if line.startswith("R269-HOLDER-SNAPSHOT "):
            try:
                holder_snapshots.append(json.loads(line.split(" ", 1)[1]))
            except json.JSONDecodeError:
                pass
    holder_status = "MISSING"
    holder_contaminated = False
    if len(holder_snapshots) >= 2:
        before = holder_snapshots[0]
        after = holder_snapshots[-1]
        holder_contaminated = any(before.get(key) != after.get(key) for key in ("vram_used_bytes", "vram_free_bytes"))
        holder_status = "CONTAMINATED" if holder_contaminated else "CLEAR"
    provenance = list(dict.fromkeys(line for line in session.splitlines() if line.startswith(("R269-HOST ", "R269-DEVICE ", "R269-DEVICE-CHECKSUM "))))
    elapsed_match = re.search(r"R269-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = elapsed_match.group(1) if elapsed_match else "missing"
    rows = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        steady = data.get("steady", {}) or {}
        walls = steady.get("walls_ms", []) or []
        rc_match = re.search(r"R269-PROCESS-DONE pid=" + pid + r" rc=(\d+)", session)
        rows[pid] = {
            "pid": pid,
            "data": data,
            "walls": walls,
            "median": steady.get("median_ms"),
            "spread": steady.get("spread_ms"),
            "release": data.get("release_knob", "missing"),
            "wheel": data.get("wheel_so_md5", "missing"),
            "generate": data.get("generate_py_md5", "missing"),
            "cache": data.get("cache_py_md5", "missing"),
            "region": "%s:%s" % (data.get("region_file", "missing"), data.get("region_line", "missing")),
            "knob": "%s:%s" % (data.get("knob_file", "missing"), data.get("knob_line", "missing")),
            "prompt_tokens": data.get("prompt_tokens", "missing"),
            "gen8_sha": data.get("gen8_sha", "missing"),
            "valid": bool(data.get("valid")),
            "rc": rc_match.group(1) if rc_match else "missing",
        }
    lines = ["# R269 graded-window release-pair terminal", ""] + provenance
    lines += [
        "CONFIGURATION brief_md5=" + md5(REPO / "evidence/p13-1218/briefs/r269.md") + "; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,0,0,1,1,0; cold_excluded=1.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "HARNESS=identity_run graded window; WINDOW=ten repetitions with cold excluded; percentages=not_computed.",
        "",
    ]
    for pid in PIDS:
        row = rows[pid]
        lines.append(
            "PROCESS pid=%s wheel_so_md5=%s generate_py_md5=%s cache_py_md5=%s release=%s region=%s knob=%s prompt_tokens=%s median_ms=%s spread_ms=%s output_digest=%s valid=%s rc=%s."
            % (pid, row["wheel"], row["generate"], row["cache"], row["release"], row["region"], row["knob"], row["prompt_tokens"], fmt(row["median"]), fmt(row["spread"]), row["gen8_sha"], str(row["valid"]).lower(), row["rc"])
        )
    on_walls = rows["p1"]["walls"] + rows["p4"]["walls"] + rows["p5"]["walls"]
    off_walls = rows["p2"]["walls"] + rows["p3"]["walls"] + rows["p6"]["walls"]
    on_median = statistics.median(on_walls) if on_walls else None
    off_median = statistics.median(off_walls) if off_walls else None
    on_sem = sem(on_walls)
    off_sem = sem(off_walls)
    combined = math.sqrt(on_sem * on_sem + off_sem * off_sem) if on_sem is not None and off_sem is not None else None
    contrast = on_median - off_median if on_median is not None and off_median is not None else None
    pair_contrasts = []
    for on_pid, off_pid in (("p1", "p2"), ("p4", "p3"), ("p5", "p6")):
        on_value = rows[on_pid]["median"]
        off_value = rows[off_pid]["median"]
        pair_contrasts.append(on_value - off_value if isinstance(on_value, (int, float)) and isinstance(off_value, (int, float)) else None)
    complete = all(rows[pid]["valid"] and len(rows[pid]["walls"]) == 9 and rows[pid]["release"] == EXPECTED_RELEASE[pid] for pid in PIDS)
    sign_agrees = bool(pair_contrasts) and all(value is not None and value != 0 for value in pair_contrasts) and (all(value > 0 for value in pair_contrasts) or all(value < 0 for value in pair_contrasts))
    digests = sorted({row["gen8_sha"] for row in rows.values()})
    identity_ok = complete and len(digests) == 1 and bool(digests[0]) and digests[0] != hashlib.sha256(b"").hexdigest()
    controls_in_band = complete and identity_ok and sign_agrees and contrast is not None and combined is not None and abs(contrast) > 3 * combined and holder_status == "CLEAR"
    status = "CLAIMED" if controls_in_band else "INSTRUMENT_FINDING"
    first_suspect = json.dumps(holder_snapshots[0].get("holders", []), separators=(",", ":")) if holder_snapshots and not controls_in_band else "none"
    lines.append("HOLDER_CONTAMINATION status=%s first_suspect=%s snapshots=%s." % (holder_status, first_suspect, json.dumps(holder_snapshots, separators=(",", ":"))))
    lines.append("RELEASE_CONTRAST on_median_ms=%s off_median_ms=%s contrast_ms=%s on_sem_ms=%s off_sem_ms=%s combined_sem_ms=%s three_sem_ms=%s sign_agrees=%s status=%s." % (fmt(on_median), fmt(off_median), fmt(contrast), fmt(on_sem), fmt(off_sem), fmt(combined), fmt(3 * combined if combined is not None else None), str(sign_agrees).lower(), status))
    lines.append("IDENTITY status=%s digests=%s." % ("PASS" if identity_ok else "FAIL", json.dumps(digests, separators=(",", ":"))))
    effective_rc = run_rc or (0 if status == "CLAIMED" else 2)
    lines.append(f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed.")
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {"status": status, "controls_in_band": controls_in_band, "first_suspect": first_suspect, "identity_status": "PASS" if identity_ok else "FAIL", "holder_status": holder_status, "holder_contaminated": holder_contaminated, "holder_snapshots": holder_snapshots, "active_card_elapsed_s": elapsed, "on_median_ms": on_median, "off_median_ms": off_median, "contrast_ms": contrast, "on_sem_ms": on_sem, "off_sem_ms": off_sem, "combined_sem_ms": combined, "pair_contrasts_ms": pair_contrasts, "complete": complete, "sign_agrees": sign_agrees, "processes": rows}
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2, default=str) + "\n")
    print(f"R269-FINALIZE status={status} identity={'PASS' if identity_ok else 'FAIL'} run_rc={effective_rc}")
    return effective_rc


if __name__ == "__main__":
    sys.exit(main())
