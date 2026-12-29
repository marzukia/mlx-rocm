#!/usr/bin/env python3
"""Finalize R269 ROUND 2 without percentages or build-comparison sentences."""

import hashlib
import inspect
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
ON_PIDS = ["p1", "p4", "p5"]
OFF_PIDS = ["p2", "p3", "p6"]
PAIRS = [("p1", "p2"), ("p4", "p3"), ("p5", "p6")]
EXPECTED_RELEASE = {"p1": "1", "p2": "0", "p3": "0", "p4": "1", "p5": "1", "p6": "0"}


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


def identity_gate(rows, completeness_met):
    survivors = [row for row in rows.values() if row["complete_process"]]
    digests = sorted({row["gen8_sha"] for row in survivors})
    return (
        completeness_met
        and len(survivors) >= 4
        and len(digests) == 1
        and bool(digests[0])
        and digests[0] != hashlib.sha256(b"").hexdigest()
    )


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
    holder_named = False
    drift_bytes = None
    drift_threshold_bytes = None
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
            drift_threshold_bytes = card_total * (3 * 0.7048 / 140.4289)
        if holder_named:
            holder_contaminated = True
            holder_status = "CONTAMINATED"
        elif drift_bytes is None or drift_threshold_bytes is None:
            holder_status = "MISSING"
        else:
            holder_contaminated = drift_bytes > drift_threshold_bytes
            holder_status = "CONTAMINATED" if holder_contaminated else "CLEAR"
    provenance = list(
        dict.fromkeys(
            line
            for line in session.splitlines()
            if line.startswith(("R269-HOST ", "R269-DEVICE ", "R269-DEVICE-CHECKSUM "))
        )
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
    lines = ["# R269 ROUND 3 graded-window release-pair terminal", ""] + provenance
    lines += [
        "CONFIGURATION brief_md5="
        + md5(REPO / "evidence/p13-1218/briefs/r269-round3.md")
        + "; wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; releases=1,0,0,1,1,0; cold_excluded=1.",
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
    on_walls = rows["p1"]["walls"] + rows["p4"]["walls"] + rows["p5"]["walls"]
    off_walls = rows["p2"]["walls"] + rows["p3"]["walls"] + rows["p6"]["walls"]
    on_median = statistics.median(on_walls) if on_walls else None
    off_median = statistics.median(off_walls) if off_walls else None
    on_sem = sem(on_walls)
    off_sem = sem(off_walls)
    combined = (
        math.sqrt(on_sem * on_sem + off_sem * off_sem)
        if on_sem is not None and off_sem is not None
        else None
    )
    contrast = (
        on_median - off_median
        if on_median is not None and off_median is not None
        else None
    )
    pair_contrasts = []
    for on_pid, off_pid in PAIRS:
        on_value = rows[on_pid]["median"]
        off_value = rows[off_pid]["median"]
        pair_contrasts.append(
            on_value - off_value
            if isinstance(on_value, (int, float))
            and isinstance(off_value, (int, float))
            else None
        )
    complete = all(
        rows[pid]["valid"]
        and rows[pid]["complete_process"]
        and len(rows[pid]["walls"]) == 9
        and rows[pid]["release"] == EXPECTED_RELEASE[pid]
        for pid in PIDS
    )
    sign_agrees = (
        bool(pair_contrasts)
        and all(value is not None and value != 0 for value in pair_contrasts)
        and (
            all(value > 0 for value in pair_contrasts)
            or all(value < 0 for value in pair_contrasts)
        )
    )
    on_complete = sum(rows[pid]["complete_process"] for pid in ON_PIDS)
    off_complete = sum(rows[pid]["complete_process"] for pid in OFF_PIDS)
    completeness_met = on_complete >= 2 and off_complete >= 2
    identity_ok = identity_gate(rows, completeness_met)
    controls_in_band = (
        completeness_met
        and identity_ok
        and sign_agrees
        and contrast is not None
        and combined is not None
        and abs(contrast) > 3 * combined
        and holder_status == "CLEAR"
    )
    partial_completion = completeness_met and not complete
    round3_free_bytes = (
        holder_snapshots[0].get("vram_free_bytes") if holder_snapshots else None
    )
    state_delta_ms = off_median - 132.3943 if off_median is not None else None
    within_three_sem = state_delta_ms is not None and abs(state_delta_ms) <= 3 * 0.4338
    state_effect = (
        "HEADROOM_IMMATERIAL_TO_WALL" if within_three_sem else "NAMED_STATE_EFFECT"
    )
    on_death_reps = [
        rows[pid]["death_rep"] for pid in ON_PIDS if rows[pid]["death_rep"] is not None
    ]
    off_death_reps = [
        rows[pid]["death_rep"] for pid in OFF_PIDS if rows[pid]["death_rep"] is not None
    ]
    prior_on_death_reps = []
    prior_path = REPO / "evidence/p13-1218/r269-round2/analysis.json"
    prior_analysis = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    prior_on_death_reps = prior_analysis.get("on_death_reps", []) or []
    prior_session_path = REPO / "evidence/p13-1218/r269-round2/session.log"
    prior_free_bytes = None
    if prior_session_path.exists():
        for line in prior_session_path.read_text(errors="replace").splitlines():
            if line.startswith("R269-HOLDER-SNAPSHOT "):
                prior_free_bytes = json.loads(line.split(" ", 1)[1]).get(
                    "vram_free_bytes"
                )
                break
    different_death = (
        bool(on_death_reps)
        and not off_death_reps
        and any(rep not in prior_on_death_reps for rep in on_death_reps)
    )
    death_capability_datum = bool(on_death_reps) and not off_death_reps
    alike = any(
        rows[on]["death_rep"] is not None
        and rows[on]["death_rep"] == rows[off]["death_rep"]
        for on, off in PAIRS
    )
    fragile = sum(1 for rep in on_death_reps if isinstance(rep, int) and rep >= 8) >= 2
    if holder_status != "CLEAR":
        status = "INSTRUMENT_FINDING"
    elif alike:
        status = "INSTRUMENT_OR_ENVIRONMENT"
    elif different_death or fragile:
        status = "CAPABILITY_FINDING"
    elif controls_in_band:
        status = "CLAIMED"
    else:
        status = "INSTRUMENT_FINDING"
    first_suspect = (
        json.dumps(holder_snapshots[0].get("holders", []), separators=(",", ":"))
        if holder_snapshots and status != "CLAIMED"
        else "none"
    )
    lines.append(
        "HOLDER_CONTAMINATION status={} first_suspect={} snapshots={}.".format(
            holder_status,
            first_suspect,
            json.dumps(holder_snapshots, separators=(",", ":")),
        )
    )
    lines.append(
        f"CONTAMINATION_GUARD holder_named={str(holder_named).lower()} drift_bytes={drift_bytes} drift_threshold_bytes={drift_threshold_bytes} threshold_basis=3*0.7048ms/140.4289ms*card_total status={holder_status}."
    )
    lines.append(
        "PRE_REGISTERED_READ completeness_met=%s partial_completion=%s on_complete_processes=%d off_complete_processes=%d on_death_reps=%s off_death_reps=%s prior_on_death_reps=%s different_death=%s death_capability_datum=%s alike=%s near_band=rep>=8 read=%s."  # noqa: UP031
        % (
            str(completeness_met).lower(),
            str(partial_completion).lower(),
            on_complete,
            off_complete,
            json.dumps(on_death_reps),
            json.dumps(off_death_reps),
            json.dumps(prior_on_death_reps),
            str(different_death).lower(),
            str(death_capability_datum).lower(),
            str(alike).lower(),
            status,
        )
    )
    lines.append(
        f"STATE_COMPARISON round2_state=holder-present round3_state=holder-free-production-like round2_median_ms=132.394300 round2_sem_ms=0.433800 round3_median_ms={fmt(off_median)} delta_ms={fmt(state_delta_ms)} three_sem_ms=1.301400 within_three_sem={str(within_three_sem).lower()} round2_session_start_free_bytes={prior_free_bytes} round3_session_start_free_bytes={round3_free_bytes} state_effect={state_effect}."
    )
    lines.append(
        f"RELEASE_CONTRAST on_median_ms={fmt(on_median)} off_median_ms={fmt(off_median)} contrast_ms={fmt(contrast)} on_sem_ms={fmt(on_sem)} off_sem_ms={fmt(off_sem)} combined_sem_ms={fmt(combined)} three_sem_ms={fmt(3 * combined if combined is not None else None)} sign_agrees={str(sign_agrees).lower()} status={status}."
    )
    identity_line = inspect.getsourcelines(identity_gate)[1]
    identity_source = inspect.getsource(identity_gate).strip().replace("\n", " ")
    lines.append(
        "IDENTITY_GATE file=scripts/r269_finalize.py line=%d source=%s"  # noqa: UP031
        % (identity_line, identity_source)
    )
    survivor_digests = sorted(
        {row["gen8_sha"] for row in rows.values() if row["complete_process"]}
    )
    dead_digests = sorted(
        {row["gen8_sha"] for row in rows.values() if not row["complete_process"]}
    )
    lines.append(
        "IDENTITY status={} survivor_digests={} dead_digests={}.".format(
            "PASS" if identity_ok else "FAIL",
            json.dumps(survivor_digests, separators=(",", ":")),
            json.dumps(dead_digests, separators=(",", ":")),
        )
    )
    effective_rc = run_rc or (0 if status == "CLAIMED" else 2)
    lines.append(
        f"TERMINAL run_rc={effective_rc}; milliseconds_primary=true; percentages=not_computed; build_comparison=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    analysis = {
        "status": status,
        "holder_named": holder_named,
        "drift_bytes": drift_bytes,
        "drift_threshold_bytes": drift_threshold_bytes,
        "round2_reference_median_ms": 132.3943,
        "round2_reference_sem_ms": 0.4338,
        "state_delta_ms": state_delta_ms,
        "within_three_sem": within_three_sem,
        "state_effect": state_effect,
        "round2_session_start_free_bytes": prior_free_bytes,
        "round3_session_start_free_bytes": round3_free_bytes,
        "controls_in_band": controls_in_band,
        "first_suspect": first_suspect,
        "identity_status": "PASS" if identity_ok else "FAIL",
        "holder_status": holder_status,
        "holder_contaminated": holder_contaminated,
        "holder_snapshots": holder_snapshots,
        "active_card_elapsed_s": elapsed,
        "on_complete_processes": on_complete,
        "off_complete_processes": off_complete,
        "completeness_met": completeness_met,
        "partial_completion": partial_completion,
        "on_death_reps": on_death_reps,
        "off_death_reps": off_death_reps,
        "prior_on_death_reps": prior_on_death_reps,
        "different_death": different_death,
        "death_capability_datum": death_capability_datum,
        "alike": alike,
        "fragile": fragile,
        "survivor_digests": survivor_digests,
        "dead_digests": dead_digests,
        "on_median_ms": on_median,
        "off_median_ms": off_median,
        "contrast_ms": contrast,
        "on_sem_ms": on_sem,
        "off_sem_ms": off_sem,
        "combined_sem_ms": combined,
        "pair_contrasts_ms": pair_contrasts,
        "complete": complete,
        "sign_agrees": sign_agrees,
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
