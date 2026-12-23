#!/usr/bin/env python3
"""Finalize the R275 alternating-driver control without computing a percentage."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
ORDER = [("A1", "A", 1, 1), ("B1", "B", 1, 2), ("B2", "B", 2, 1), ("A2", "A", 2, 2)]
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


def sem(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r275_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session = (out / "session.log").read_text(errors="replace")
    rows = {}
    raw_md5 = {}
    for pid, driver, round_number, position in ORDER:
        path = out / f"{pid}.json"
        data = json.loads(path.read_text())
        steady = data.get("steady") or {}
        reps = data.get("reps") or []
        rc_match = re.search(r"R275-PROCESS-DONE pid=" + pid + r".*? rc=(\d+)", session)
        rows[pid] = {
            "driver": driver,
            "round": round_number,
            "position": position,
            "valid": bool(data.get("valid")),
            "rc": int(rc_match.group(1)) if rc_match else -1,
            "median_ms": steady.get("median_ms"),
            "walls_ms": steady.get("walls_ms") or [],
            "gen8_sha": data.get("gen8_sha"),
            "wheel_so_md5": data.get("wheel_so_md5"),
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
        for row in rows.values()
    )
    identity = complete and all(
        row["gen8_sha"] == EXPECTED_GEN8 and row["wheel_so_md5"] == EXPECTED_SO
        for row in rows.values()
    )
    holder_snapshots = []
    for line in session.splitlines():
        if line.startswith("R275-HOLDER-SNAPSHOT "):
            holder_snapshots.append(json.loads(line.split(" ", 1)[1]))
    holder_status = (
        "CONTAMINATED"
        if any(snapshot.get("holders") for snapshot in holder_snapshots)
        else "CLEAR"
    )
    medians = {pid: row["median_ms"] for pid, row in rows.items()}
    a_median = statistics.median([medians["A1"], medians["A2"]])
    b_median = statistics.median([medians["B1"], medians["B2"]])
    difference = abs(a_median - b_median)
    a_walls = rows["A1"]["walls_ms"] + rows["A2"]["walls_ms"]
    b_walls = rows["B1"]["walls_ms"] + rows["B2"]["walls_ms"]
    difference_sem = math.sqrt(sem(a_walls) ** 2 + sem(b_walls) ** 2)
    pooled_three_sigma = 3 * difference_sem
    between_three_sigma = 3 * sem(list(medians.values()))
    acceptance_band = max(pooled_three_sigma, between_three_sigma)
    round1 = medians["A1"] - medians["B1"]
    round2 = medians["B2"] - medians["A2"]
    position_term = statistics.mean([round1, round2])
    position_sem = sem([round1, round2])
    paired_contrast = statistics.mean(
        [medians["A1"] - medians["B1"], medians["A2"] - medians["B2"]]
    )
    paired_sem = sem([medians["A1"] - medians["B1"], medians["A2"] - medians["B2"]])
    if run_rc != 0 or not complete or not identity or holder_status != "CLEAR":
        read = "INSTRUMENT_FINDING"
    elif difference > acceptance_band:
        read = "RULER_CAUSE"
    else:
        read = "ABSOLUTE_LEVEL_ANOMALY"
    analysis = {
        "status": read,
        "run_rc": run_rc,
        "complete": complete,
        "identity_status": "PASS" if identity else "FAIL",
        "holder_list_status": holder_status,
        "driver_medians_ms": {"A": a_median, "B": b_median},
        "absolute_difference_ms": difference,
        "noise": {
            "pooled_three_sigma_ms": pooled_three_sigma,
            "between_process_three_sigma_ms": between_three_sigma,
            "acceptance_band_ms": acceptance_band,
            "method": "three times the larger of the pooled repetition-difference SEM and the between-process SEM",
        },
        "position_term": {
            "ms": position_term,
            "sem_ms": position_sem,
            "method": "mean of round-specific first-minus-second contrasts; ABBA order",
        },
        "paired_contrast": {
            "ms": paired_contrast,
            "sem_ms": paired_sem,
            "method": "mean of round-matched A-minus-B contrasts",
        },
        "processes": rows,
        "raw_file_md5": raw_md5,
        "percentage": "NOT_COMPUTED",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R275 alternating-driver control",
        "",
        f"STATUS={read}; COMPLETE={str(complete).lower()}; IDENTITY={'PASS' if identity else 'FAIL'}; HOLDER_LIST={holder_status}; PERCENTAGE=NOT_COMPUTED.",
        f"DRIVER_A_MEDIAN_MS={a_median}; DRIVER_B_MEDIAN_MS={b_median}; ABSOLUTE_DIFFERENCE_MS={difference}; ACCEPTANCE_BAND_MS={acceptance_band}.",
        f"POSITION_TERM_MS={position_term}; POSITION_SEM_MS={position_sem}; PAIRED_CONTRAST_MS={paired_contrast}; PAIRED_SEM_MS={paired_sem}.",
        f"NOISE pooled_three_sigma_ms={pooled_three_sigma}; between_process_three_sigma_ms={between_three_sigma}; method=larger of pooled repetition-difference SEM and between-process SEM.",
    ]
    for pid, driver, round_number, position in ORDER:
        row = rows[pid]
        lines.append(
            f"PROCESS pid={pid}; driver={driver}; round={round_number}; position={position}; valid={str(row['valid']).lower()}; rc={row['rc']}; median_ms={row['median_ms']}; gen8_digest={row['gen8_sha']}; wheel_so_md5={row['wheel_so_md5']}."
        )
        for record in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={record.get('rep')}; wall_ms={record.get('wall_ms')}; free_before_bytes={record.get('free_card_memory_before_bytes')}; free_after_bytes={record.get('free_card_memory_after_bytes')}; allocation_failures_delta={record.get('allocation_failures_delta')}; stream_sha={record.get('stream_sha')}; error={record.get('error')}."
            )
    lines.append("HOLDER_SNAPSHOTS " + json.dumps(holder_snapshots, sort_keys=True))
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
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
        "# R275 alternating-driver bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": read,
                "difference_ms": difference,
                "acceptance_band_ms": acceptance_band,
                "identity": analysis["identity_status"],
            },
            sort_keys=True,
        )
    )
    return 0 if read in {"RULER_CAUSE", "ABSOLUTE_LEVEL_ANOMALY"} else 2


if __name__ == "__main__":
    sys.exit(main())
