#!/usr/bin/env python3
"""Finalize the R283 allocator-cache board without computing percentages."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

EXPECTED_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
EXPECTED_FROZEN = "827fc065c4d507d7549af16a45b98846"
EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
SPECS = (
    ("r283_on_1", "1", "on"),
    ("r283_off_1", "0", "off"),
    ("r283_off_2", "0", "off"),
    ("r283_on_2", "1", "on"),
    ("r283_on_3", "1", "on"),
    ("r283_off_3", "0", "off"),
)
REQUIRED_FIELDS = {
    "cache_bytes_before_prompt",
    "cache_bytes_after_prompt",
    "active_bytes_before_prompt",
    "active_bytes_after_prompt",
    "cached_block_count_before_prompt",
    "cached_block_count_after_prompt",
    "wall_ms",
    "wall_unit",
    "release_knob",
    "wheel_so_md5",
}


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


def median(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(values) if values else None


def spread(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return max(values) - min(values) if values else None


def cache_pattern(rows):
    values = [row.get("cache_bytes_after_prompt") for row in rows]
    numeric = [value for value in values if isinstance(value, (int, float))]
    collapses = any(
        isinstance(row.get("cache_bytes_after_prompt"), (int, float))
        and isinstance(row.get("cache_bytes_before_prompt"), (int, float))
        and row["cache_bytes_after_prompt"] < row["cache_bytes_before_prompt"]
        for row in rows
    )
    regrows = any(
        isinstance(numeric[index], (int, float))
        and isinstance(numeric[index - 1], (int, float))
        and numeric[index] > numeric[index - 1]
        for index in range(1, len(numeric))
    )
    return {
        "cache_after_bytes": values,
        "collapses": collapses,
        "regrows": regrows,
        "flat": len(set(numeric)) <= 1 if numeric else False,
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r283_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rows = {}
    raw_md5 = {}
    for pid, release, group in SPECS:
        data = load_json(out / f"{pid}.json")
        reps = data.get("reps") or []
        match = re.search(
            r"R283-PROCESS-DONE pid=" + re.escape(pid) + r" .*? rc=(\d+)", session
        )
        rc = int(match.group(1)) if match else -1
        steady = [row for row in reps if not row.get("cold") and "error" not in row]
        walls = [row.get("wall_ms") for row in steady]
        counters_present = bool(reps) and all(
            REQUIRED_FIELDS <= set(row) for row in reps
        )
        row = {
            "pid": pid,
            "release": release,
            "group": group,
            "valid": bool(data.get("valid")) and rc == 0,
            "rc": rc,
            "median_ms": median(walls),
            "spread_ms": spread(walls),
            "walls_ms": walls,
            "reps": reps,
            "counters_present": counters_present and bool(data.get("counters_present")),
            "release_knob": data.get("release_knob"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "prompt_tokens": data.get("prompt_tokens"),
            "prompt_sha256": data.get("prompt_sha256"),
            "gen8_sha": data.get("gen8_sha"),
            "cache_pattern": cache_pattern(reps),
        }
        rows[pid] = row
        for relative in (f"{pid}.json", f"{pid}/process.log"):
            path = out / relative
            if path.exists():
                raw_md5[relative] = md5(path)
    if session_path.exists():
        raw_md5["session.log"] = md5(session_path)
    snapshots = []
    for line in session.splitlines():
        if line.startswith("R283-HOLDER-SNAPSHOT "):
            try:
                snapshots.append(json.loads(line.split(" ", 1)[1]))
            except ValueError:
                pass
    holder_status = (
        "CLEAR"
        if snapshots and all(not (item.get("holders") or []) for item in snapshots)
        else "CONTAMINATED_FOR_CLASS_PRICING"
    )
    identity = all(
        row["valid"]
        and row["counters_present"]
        and row["release_knob"] == row["release"]
        and row["wheel_so_md5"] == EXPECTED_SO
        and row["prompt_tokens"] == 978
        and row["prompt_sha256"] == EXPECTED_PROMPT_SHA
        and row["gen8_sha"] == EXPECTED_GEN8
        for row in rows.values()
    )
    on_patterns = [
        row["cache_pattern"] for row in rows.values() if row["group"] == "on"
    ]
    off_patterns = [
        row["cache_pattern"] for row in rows.values() if row["group"] == "off"
    ]
    counters_missing = sum(not row["counters_present"] for row in rows.values())
    if counters_missing:
        mechanism_read = "COUNTERS_MISSING"
    elif all(
        pattern["collapses"] and pattern["regrows"] for pattern in on_patterns
    ) and all(pattern["flat"] for pattern in off_patterns):
        mechanism_read = "MECHANISM_NAMED_WITH_MEASUREMENT"
    elif all(pattern["flat"] for pattern in on_patterns + off_patterns):
        mechanism_read = "CHURN_STORY_NOT_PUBLISHED"
    else:
        mechanism_read = "MECHANISM_UNRESOLVED"
    deaths = [
        {
            "pid": pid,
            "rep": rep.get("rep"),
            "error": rep.get("error"),
            "requested_allocation_bytes": rep.get("requested_allocation_bytes"),
        }
        for pid, row in rows.items()
        for rep in row["reps"]
        if rep.get("error")
    ]
    elapsed_match = re.search(r"R283-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = int(elapsed_match.group(1)) if elapsed_match else None
    complete = (
        run_rc == 0
        and all(row["valid"] and row["counters_present"] for row in rows.values())
        and identity
        and holder_status == "CLEAR"
    )
    status = "COMPLETE" if complete else "INSTRUMENT_FINDING"
    start_match = re.search(r"R283-START .*?record_head=([0-9a-f]+)", session)
    live_match = re.search(r"R283-START .*?live_head=([0-9a-f]+|unknown)", session)
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "mechanism_read": mechanism_read,
        "counters_missing": counters_missing,
        "death_count": len(deaths),
        "holder_status": holder_status,
        "identity": "MATCH" if identity else "MISMATCH",
        "rows": rows,
        "deaths": deaths,
        "holder_snapshots": snapshots,
        "raw_file_md5": raw_md5,
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R283 allocator-cache board terminal",
        "",
        f"STATUS={status}; MECHANISM={mechanism_read}; HOLDER={holder_status}; IDENTITY={'MATCH' if identity else 'MISMATCH'}; DEATHS={len(deaths)}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
    ]
    for pid, row in rows.items():
        pattern = row["cache_pattern"]
        lines.append(
            f"PROCESS pid={pid}; release={row['release']}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; counters_present={row['counters_present']}; rc={row['rc']}; cache_after_bytes={json.dumps(pattern['cache_after_bytes'])}; collapses={pattern['collapses']}; regrows={pattern['regrows']}; flat={pattern['flat']}."
        )
    for death in deaths:
        lines.append(
            f"DEATH pid={death['pid']}; rep={death['rep']}; requested_allocation_bytes={death['requested_allocation_bytes']}; error={death['error']}."
        )
    lines.append("HOLDER_SNAPSHOTS " + json.dumps(snapshots, sort_keys=True))
    lines.append(
        f"TERMINAL run_rc={run_rc}; milliseconds_primary=true; anchor_math=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = {
        "record_head": start_match.group(1) if start_match else "unknown",
        "live_head": live_match.group(1) if live_match else "unknown",
        "expected_wheel_so_md5": EXPECTED_SO,
        "expected_frozen_probe_md5": EXPECTED_FROZEN,
        "published_processes": 6,
        "executed_measured_processes": len(rows),
        "composition": "on_3+off_3",
        "active_card_elapsed_s": elapsed,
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
        "# R283 allocator-cache board bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "mechanism_read": mechanism_read,
                "death_count": len(deaths),
                "active_card_elapsed_s": elapsed,
                "counters_missing": counters_missing,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
