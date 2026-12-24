#!/usr/bin/env python3
"""Package the separate R289 cost-probe and graded-ruler banks."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

EXPECTED_FROZEN = "827fc065c4d507d7549af16a45b98846"
EXPECTED_SO = "637ff91e27b1ed966bec41335bd6e674"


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


def read_cost_records(out):
    session = out / "cost" / "session.log"
    if not session.exists():
        return []
    records = []
    for line in session.read_text(errors="replace").splitlines():
        if not line.startswith("R289-COST-RELEASE "):
            continue
        try:
            records.append(json.loads(line.split(" ", 1)[1]))
        except ValueError:
            continue
    return records


def summarize_cost(records):
    by_pid = {}
    for record in records:
        by_pid.setdefault(record.get("process_id", "unknown"), []).append(record)
    processes = {}
    for pid, rows in by_pid.items():
        processes[pid] = {
            "release_knob": rows[0].get("release_knob"),
            "count": len(rows),
            "release_wall_median_ms": median(
                row.get("release_wall_ms") for row in rows
            ),
            "cache_after_line_289": [row.get("cache_after_line_289") for row in rows],
        }
    on = [
        row for row in records if row.get("release_knob") == "1" and not row.get("cold")
    ]
    off = [
        row for row in records if row.get("release_knob") == "0" and not row.get("cold")
    ]
    on_cost = median(row.get("release_wall_ms") for row in on)
    off_cost = median(row.get("release_wall_ms") for row in off)
    on_zero = bool(on) and all(row.get("cache_after_line_289") == 0 for row in on)
    off_nonzero = bool(off) and all(
        isinstance(row.get("cache_after_line_289"), (int, float))
        and row["cache_after_line_289"] > 0
        for row in off
    )
    both_zero = (
        bool(on)
        and bool(off)
        and all(row.get("cache_after_line_289") == 0 for row in on + off)
    )
    if both_zero:
        liveness = "INERT"
    elif on_zero and off_nonzero:
        liveness = "LIVE"
    else:
        liveness = "MIXED"
    if on_cost is None or off_cost is None:
        mechanism = "INSTRUMENT_FINDING"
    elif on_cost >= 4 and off_cost < 1:
        mechanism = "PRICED"
    else:
        mechanism = "NOT_PRICED"
    both_negative = (
        on_cost is not None and off_cost is not None and on_cost < 4 and off_cost >= 1
    )
    if liveness == "LIVE" and both_negative:
        driver_story = "DEAD"
    elif liveness == "LIVE":
        driver_story = "NOT_TRIGGERED"
    else:
        driver_story = "NOT_EVALUATED"
    return {
        "record_count": len(records),
        "processes": processes,
        "records": records,
        "fixed_reads": {
            "switch_liveness": liveness,
            "on_cache_after_line_289_zero": on_zero,
            "off_cache_after_line_289_nonzero": off_nonzero,
            "on_release_wall_median_ms": on_cost,
            "off_release_wall_median_ms": off_cost,
            "mechanism_read": mechanism,
            "both_negative": both_negative,
            "driver_work_story": driver_story,
            "pairing_claim": "VOID" if liveness == "INERT" else "NOT_VOID",
        },
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r289_package.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    cost_records = read_cost_records(out)
    cost = summarize_cost(cost_records)
    graded = load_json(out / "graded" / "analysis.json")
    root_session = (
        (out / "session.log").read_text(errors="replace")
        if (out / "session.log").exists()
        else ""
    )
    elapsed_match = re.search(r"R289-DONE .*active_card_elapsed_s=(\d+)", root_session)
    elapsed = int(elapsed_match.group(1)) if elapsed_match else None
    graded_status = graded.get("status", "INSTRUMENT_FINDING")
    fixed = cost["fixed_reads"]
    if fixed["switch_liveness"] == "INERT":
        headline = "SWITCH_INERT_ON_GRADED_PATH"
    elif fixed["driver_work_story"] == "DEAD":
        headline = "DRIVER_WORK_STORY_DEAD"
    elif (
        run_rc == 0
        and graded_status in {"COMPLETE", "COMPLETE_SESSION_SHIFT"}
        and cost_records
    ):
        headline = "R289_COMPLETE"
    else:
        headline = "R289_INSTRUMENT_FINDING"
    scripts = Path(__file__).resolve().parent
    analysis = {
        "status": graded_status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "headline": headline,
        "fixed_reads": fixed,
        "cost_probe": cost,
        "graded_ruler": graded,
        "instrument_md5": {
            "cost_probe": md5(scripts / "r289_cost_probe.py"),
            "graded_observer": md5(scripts / "r289_observer.py"),
            "graded_finalizer": md5(scripts / "r289_graded_finalize.py"),
            "runner": md5(scripts / "r289_run.sh"),
            "frozen_probe_expected": EXPECTED_FROZEN,
            "wheel_so_expected": EXPECTED_SO,
        },
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R289 - cost probe, not the graded ruler + frozen graded ruler",
        "",
        f"STATUS={graded_status}; HEADLINE={headline}; SWITCH={fixed['switch_liveness']}; MECHANISM={fixed['mechanism_read']}; DRIVER_WORK={fixed['driver_work_story']}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        "FIXED_READ " + json.dumps(fixed, sort_keys=True),
    ]
    for record in cost_records:
        lines.append("COST_RELEASE " + json.dumps(record, sort_keys=True))
    lines.append("GRADED_RULER")
    graded_terminal = out / "graded" / "terminal.md"
    if graded_terminal.exists():
        lines.extend(graded_terminal.read_text(errors="replace").splitlines())
    else:
        lines.append("GRADED_TERMINAL_MISSING")
    (out / "terminal.md").write_text("\n".join(lines) + "\n")

    def files():
        return sorted(
            path
            for path in out.rglob("*")
            if path.is_file()
            and not (
                path.parent == out
                and path.name in {"MD5SUMS", "FILE-COUNT.txt", "package.log"}
            )
        )

    manifest_files = files()
    manifest = [
        "# R289 - cost probe, not the graded ruler + frozen graded ruler",
        "",
        "The cost probe and frozen graded ruler are separate instruments under one holder session. Raw banks are preserved in cost/ and graded/.",
        "",
    ]
    manifest.extend(f"- {path.relative_to(out).as_posix()}" for path in manifest_files)
    (out / "MANIFEST.md").write_text("\n".join(manifest) + "\n")
    checksum_files = files()
    (out / "MD5SUMS").write_text(
        "".join(
            f"{md5(path)}  {path.relative_to(out).as_posix()}\n"
            for path in checksum_files
        )
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(checksum_files)}\n")
    print(
        json.dumps(
            {
                "headline": headline,
                "cost_records": len(cost_records),
                "graded_status": graded_status,
            },
            sort_keys=True,
        )
    )
    return 0 if cost_records and graded else 2


if __name__ == "__main__":
    sys.exit(main())
