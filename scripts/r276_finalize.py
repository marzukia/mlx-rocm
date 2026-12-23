#!/usr/bin/env python3
"""Finalize the R276 resident-size ladder without a speed percentage."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
RUNGS = (
    ("r150", 157286400, "passive"),
    ("r1g", 1073741824, "passive"),
    ("r4g", 4294967296, "passive"),
    ("ractive", 1048576, "active"),
)
SLOTS = ("a", "b")
REP_FIELDS = (
    "rep",
    "cold",
    "wall_ms",
    "stream_sha",
    "error",
    "free_card_memory_before_bytes",
    "free_card_memory_after_bytes",
    "allocation_failures_before",
    "allocation_failures_after",
    "allocation_failures_delta",
)


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def sem(values):
    values = list(values)
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def numeric_median(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(values) if values else None


def snapshot_phase(snapshot):
    return str(snapshot.get("phase", "")).removeprefix("phase=")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r276_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rows = {}
    raw_md5 = {}
    for rung, _bytes, _mode in RUNGS:
        for slot in SLOTS:
            pid = rung + slot
            data = load_json(out / (pid + ".json"))
            steady = data.get("steady") or {}
            reps = data.get("reps") or []
            match = re.search(
                r"R276-PROCESS-DONE pid=" + re.escape(pid) + r" rc=(\d+)", session
            )
            rows[pid] = {
                "pid": pid,
                "rung": rung,
                "slot": slot,
                "valid": bool(data.get("valid")),
                "rc": int(match.group(1)) if match else -1,
                "median_ms": steady.get("median_ms"),
                "walls_ms": steady.get("walls_ms") or [],
                "gen8_sha": data.get("gen8_sha"),
                "wheel_so_md5": data.get("wheel_so_md5"),
                "release_knob": data.get("release_knob"),
                "arm": data.get("arm"),
                "reps": [
                    {key: record.get(key) for key in REP_FIELDS} for record in reps
                ],
            }
            for relative in (pid + ".json", rung + "/" + pid + "/process.log"):
                path = out / relative
                if path.exists():
                    raw_md5[relative] = md5(path)
    if session_path.exists():
        raw_md5["session.log"] = md5(session_path)
    complete = all(
        row["valid"]
        and row["rc"] == 0
        and len(row["reps"]) == 10
        and len(row["walls_ms"]) == 9
        and row["release_knob"] == "0"
        and row["arm"] == "OFF"
        for row in rows.values()
    )
    identity = complete and all(
        row["gen8_sha"] == EXPECTED_GEN8 and row["wheel_so_md5"] == EXPECTED_SO
        for row in rows.values()
    )
    snapshots = []
    ready = {}
    for line in session.splitlines():
        if line.startswith("R276-HOLDER-SNAPSHOT "):
            try:
                snapshots.append(json.loads(line.split(" ", 1)[1]))
            except ValueError:
                pass
        elif line.startswith("R276-RESIDENT-READY "):
            try:
                payload = json.loads(line.split(" ", 1)[1])
                ready[payload.get("label")] = payload
            except ValueError:
                pass
    resident_ok = True
    for rung, _bytes, _mode in RUNGS:
        payload = ready.get(rung)
        if not payload:
            resident_ok = False
            continue
        pid = payload.get("pid")
        for phase in ("rung_" + rung + "_before", "rung_" + rung + "_after"):
            matching = [item for item in snapshots if snapshot_phase(item) == phase]
            if not matching:
                resident_ok = False
                continue
            holders = matching[-1].get("holders") or []
            if not holders or any(holder.get("pid") != pid for holder in holders):
                resident_ok = False
    initial = [item for item in snapshots if snapshot_phase(item) == "before"]
    teardown = [item for item in snapshots if snapshot_phase(item) == "after_teardown"]
    initial_clear = bool(initial) and not (initial[-1].get("holders") or [])
    after_teardown_clear = bool(teardown) and not (teardown[-1].get("holders") or [])
    holder_status = (
        "CLEAR" if resident_ok and initial_clear and after_teardown_clear else "FAIL"
    )
    probe_status = (
        "PASS"
        if "R276-HOST " in session
        and "R276-DEVICE " in session
        and "R268-PROBE-ABORT" not in session
        and "R276-HOST-ABORT" not in session
        else "FAIL"
    )
    rung_rows = []
    for rung, requested, mode in RUNGS:
        process_rows = [rows[rung + slot] for slot in SLOTS]
        medians = [row["median_ms"] for row in process_rows]
        rung_rows.append(
            {
                "rung": rung,
                "requested_bytes": requested,
                "mode": mode,
                "resident": ready.get(rung),
                "process_medians_ms": {
                    row["pid"]: row["median_ms"] for row in process_rows
                },
                "median_of_process_medians_ms": numeric_median(medians),
                "pooled_steady_walls_ms": [
                    wall for row in process_rows for wall in row["walls_ms"]
                ],
            }
        )
    passive = [
        row
        for row in rung_rows
        if row["mode"] == "passive" and row["median_of_process_medians_ms"] is not None
    ]
    slope = None
    if len(passive) >= 2:
        x_values = [row["requested_bytes"] / (1024**3) for row in passive]
        y_values = [row["median_of_process_medians_ms"] for row in passive]
        x_mean = statistics.mean(x_values)
        y_mean = statistics.mean(y_values)
        denominator = sum((value - x_mean) ** 2 for value in x_values)
        if denominator:
            slope = (
                sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values))
                / denominator
            )
    active = next(row for row in rung_rows if row["rung"] == "ractive")
    small = next(row for row in rung_rows if row["rung"] == "r150")
    active_delta = None
    if (
        active["median_of_process_medians_ms"] is not None
        and small["median_of_process_medians_ms"] is not None
    ):
        active_delta = (
            active["median_of_process_medians_ms"]
            - small["median_of_process_medians_ms"]
        )
    all_walls = [wall for row in rows.values() for wall in row["walls_ms"]]
    status = (
        "COMPLETE"
        if run_rc == 0
        and complete
        and identity
        and holder_status == "CLEAR"
        and probe_status == "PASS"
        and resident_ok
        else "INSTRUMENT_FINDING"
    )
    read = "UNRULED" if status == "COMPLETE" else "INSTRUMENT_FINDING"
    analysis = {
        "status": status,
        "read": read,
        "run_rc": run_rc,
        "complete": complete,
        "identity_status": "PASS" if identity else "FAIL",
        "holder_list_status": holder_status,
        "probe_status": probe_status,
        "resident_ok": resident_ok,
        "initial_holder_clear": initial_clear,
        "after_teardown_clear": after_teardown_clear,
        "rungs": rung_rows,
        "passive_slope_ms_per_gib": slope,
        "active_small_minus_150mib_ms": active_delta,
        "noise": {
            "pooled_steady_sem_ms": sem(all_walls),
            "method": "descriptive only; no gate or contamination verdict is inferred from this SEM",
        },
        "processes": rows,
        "holder_snapshots": snapshots,
        "raw_file_md5": raw_md5,
        "percentage": "NOT_COMPUTED",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R276 resident-size ladder terminal",
        "",
        f"STATUS={status}; READ={read}; COMPLETE={str(complete).lower()}; IDENTITY={'PASS' if identity else 'FAIL'}; HOLDER_LIST={holder_status}; PROBE={probe_status}; PERCENTAGE=NOT_COMPUTED.",
        f"PASSIVE_SLOPE_MS_PER_GIB={slope}; ACTIVE_SMALL_MINUS_150MIB_MS={active_delta}.",
    ]
    for row in rung_rows:
        lines.append(
            f"RUNG label={row['rung']}; requested_bytes={row['requested_bytes']}; mode={row['mode']}; median_of_process_medians_ms={row['median_of_process_medians_ms']}; process_medians_ms={json.dumps(row['process_medians_ms'], sort_keys=True)}."
        )
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; valid={str(row['valid']).lower()}; rc={row['rc']}; median_ms={row['median_ms']}; release_knob={row['release_knob']}; arm={row['arm']}; gen8_digest={row['gen8_sha']}; wheel_so_md5={row['wheel_so_md5']}."
        )
        for record in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={record.get('rep')}; wall_ms={record.get('wall_ms')}; free_before_bytes={record.get('free_card_memory_before_bytes')}; free_after_bytes={record.get('free_card_memory_after_bytes')}; allocation_failures_delta={record.get('allocation_failures_delta')}; stream_sha={record.get('stream_sha')}; error={record.get('error')}."
            )
    lines.append("HOLDER_SNAPSHOTS " + json.dumps(snapshots, sort_keys=True))
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    start_match = re.search(r"R276-START .*?record_head=([0-9a-f]+)", session)
    live_match = re.search(r"R276-START .*?live_head=([0-9a-f]+|unknown)", session)
    elapsed_match = re.search(r"R276-DONE .*active_card_elapsed_s=(\d+)", session)
    provenance = {
        "record_head": start_match.group(1) if start_match else "unknown",
        "live_head": live_match.group(1) if live_match else "unknown",
        "expected_wheel_so_md5": EXPECTED_SO,
        "expected_gen8_sha": EXPECTED_GEN8,
        "driver": "A frozen R115 timed path",
        "release_knob": "0",
        "repetitions": 10,
        "cold_excluded": 1,
        "rungs": [
            {"rung": rung, "requested_bytes": requested, "mode": mode}
            for rung, requested, mode in RUNGS
        ],
        "active_card_elapsed_s": int(elapsed_match.group(1)) if elapsed_match else None,
        "raw_file_md5": raw_md5,
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name
        not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(out)}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R276 resident-size ladder bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "read": read,
                "passive_slope_ms_per_gib": slope,
                "active_small_minus_150mib_ms": active_delta,
                "identity": analysis["identity_status"],
                "holder_list": holder_status,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
