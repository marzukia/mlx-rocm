#!/usr/bin/env python3
"""Finalize R278 without computing an anchor percentage."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
GATE_LINE_MS = 127.2232
REFERENCE_MEDIAN_MS = 122.807
NEUTRAL_BAND_MS = 2.11
PIDS = ("p1", "p2", "p3")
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
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r278_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session = (out / "session.log").read_text(errors="replace")
    rows = {}
    raw_md5 = {}
    for pid in PIDS:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text())
        steady = data.get("steady") or {}
        reps = data.get("reps") or []
        match = re.search(r"R278-PROCESS-DONE pid=" + pid + r".*? rc=(\d+)", session)
        rows[pid] = {
            "valid": bool(data.get("valid")),
            "rc": int(match.group(1)) if match else -1,
            "median_ms": steady.get("median_ms"),
            "walls_ms": steady.get("walls_ms") or [],
            "gen8_sha": data.get("gen8_sha"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "release_knob": data.get("release_knob"),
            "arm": data.get("arm"),
            "reps": [{key: record.get(key) for key in REP_FIELDS} for record in reps],
        }
        raw_md5[f"{pid}.json"] = md5(path)
        raw_md5[f"{pid}/process.log"] = md5(out / pid / "process.log")
    raw_md5["session.log"] = md5(out / "session.log")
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
    holder_snapshots = []
    for line in session.splitlines():
        if line.startswith("R278-HOLDER-SNAPSHOT "):
            holder_snapshots.append(json.loads(line.split(" ", 1)[1]))
    holder_status = (
        "MISSING"
        if not holder_snapshots
        else (
            "CONTAMINATED"
            if any(snapshot.get("holders") for snapshot in holder_snapshots)
            else "CLEAR"
        )
    )
    probe_status = (
        "PASS"
        if "R278-HOST " in session
        and "R278-DEVICE " in session
        and "R268-PROBE-ABORT" not in session
        else "FAIL"
    )
    medians = [row["median_ms"] for row in rows.values()]
    median = statistics.median(medians)
    gate_status = "PASS" if median <= GATE_LINE_MS else "FAIL"
    if abs(median - REFERENCE_MEDIAN_MS) <= NEUTRAL_BAND_MS:
        change_read = "NEUTRAL_ON_ANSWER_KEY_REGION"
    elif median > REFERENCE_MEDIAN_MS:
        change_read = "COST_ON_ANSWER_KEY_REGION"
    else:
        change_read = "IMPROVEMENT_ON_ANSWER_KEY_REGION"
    instrument_status = (
        "COMPLETE"
        if run_rc == 0
        and complete
        and identity
        and holder_status == "CLEAR"
        and probe_status == "PASS"
        else "INSTRUMENT_FINDING"
    )
    analysis = {
        "status": instrument_status,
        "gate_status": gate_status,
        "change_read": change_read,
        "run_rc": run_rc,
        "complete": complete,
        "identity_status": "PASS" if identity else "FAIL",
        "holder_list_status": holder_status,
        "probe_status": probe_status,
        "acceptance": {
            "gate_line_ms": GATE_LINE_MS,
            "reference_median_ms": REFERENCE_MEDIAN_MS,
            "neutral_band_ms": NEUTRAL_BAND_MS,
            "region": "driver A answer-key region; line-REMOVED state",
        },
        "median_of_process_medians_ms": median,
        "process_medians_ms": {pid: row["median_ms"] for pid, row in rows.items()},
        "processes": rows,
        "raw_file_md5": raw_md5,
        "percentage": "NOT_COMPUTED",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R278 line-REMOVED driver-A control",
        "",
        f"STATUS={instrument_status}; GATE={gate_status}; CHANGE_READ={change_read}; COMPLETE={str(complete).lower()}; IDENTITY={'PASS' if identity else 'FAIL'}; HOLDER_LIST={holder_status}; PROBE={probe_status}; PERCENTAGE=NOT_COMPUTED.",
        f"MEDIAN_OF_PROCESS_MEDIANS_MS={median}; GATE_LINE_MS={GATE_LINE_MS}; REFERENCE_MEDIAN_MS={REFERENCE_MEDIAN_MS}; NEUTRAL_BAND_MS={NEUTRAL_BAND_MS}.",
    ]
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; valid={str(row['valid']).lower()}; rc={row['rc']}; median_ms={row['median_ms']}; release_knob={row['release_knob']}; arm={row['arm']}; gen8_digest={row['gen8_sha']}; wheel_so_md5={row['wheel_so_md5']}."
        )
        for record in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={record.get('rep')}; wall_ms={record.get('wall_ms')}; free_before_bytes={record.get('free_card_memory_before_bytes')}; free_after_bytes={record.get('free_card_memory_after_bytes')}; allocation_failures_delta={record.get('allocation_failures_delta')}; stream_sha={record.get('stream_sha')}; error={record.get('error')}."
            )
    lines.append("HOLDER_SNAPSHOTS " + json.dumps(holder_snapshots, sort_keys=True))
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = {
        "executed_head": re.search(r"R278-START .*?head=([0-9a-f]+)", session).group(1),
        "expected_wheel_so_md5": EXPECTED_SO,
        "expected_gen8_sha": EXPECTED_GEN8,
        "release_knob": "0",
        "driver": "A frozen R115 timed path",
        "processes": list(PIDS),
        "repetitions": 10,
        "cold_excluded": 1,
        "raw_file_md5": raw_md5,
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )
    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(out)}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R278 line-REMOVED driver-A bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": instrument_status,
                "gate_status": gate_status,
                "change_read": change_read,
                "median_ms": median,
                "identity": analysis["identity_status"],
            },
            sort_keys=True,
        )
    )
    return 0 if instrument_status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
