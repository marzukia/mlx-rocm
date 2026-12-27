#!/usr/bin/env python3
"""Finalize the R290 prompt-pass cost probe without percentages or gate words."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

EXPECTED_SO = "637ff91e27b1ed966bec41335bd6e674"
EXPECTED_FROZEN = "827fc065c4d507d7549af16a45b98846"
EXPECTED_PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
SPECS = (
    ("r290_on_1", "1", 1, 1),
    ("r290_off_1", "0", 1, 2),
    ("r290_off_2", "0", 2, 1),
    ("r290_on_2", "1", 2, 2),
)
REGIONS = ("line_289", "line_290", "lines_291_292", "line_295", "lines_299_311")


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


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r290_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rc_by_pid = {}
    env_by_pid = {}
    region_records = []
    parse_errors = []
    for line in session.splitlines():
        if line.startswith("R279-PROCESS-DONE "):
            match = re.search(r"pid=(\S+).*? rc=(\d+)", line)
            if match:
                rc_by_pid[match.group(1)] = int(match.group(2))
        elif line.startswith("R269-ENV "):
            try:
                env = json.loads(line.split(" ", 1)[1])
                env_by_pid[env.get("process_id", "unknown")] = env
            except ValueError:
                parse_errors.append("R269-ENV")
        elif line.startswith("R290-REGION "):
            try:
                region_records.append(json.loads(line.split(" ", 1)[1]))
            except ValueError:
                parse_errors.append("R290-REGION")
    elapsed_match = re.search(r"R279-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = int(elapsed_match.group(1)) if elapsed_match else None
    rows = {}
    deaths = []
    counter_failures = 0
    for pid, release, round_number, position in SPECS:
        data = load_json(out / (pid + ".json"))
        reps = data.get("reps") or []
        steady = data.get("steady") or {}
        env = env_by_pid.get(pid, {})
        row = {
            "pid": pid,
            "release": release,
            "round": round_number,
            "position": position,
            "valid": bool(data.get("valid")),
            "rc": rc_by_pid.get(pid, -1),
            "median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "walls_ms": steady.get("walls_ms") or [],
            "reps": reps,
            "gen8_sha": data.get("gen8_sha"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "release_knob": data.get("release_knob"),
            "prompt_tokens": data.get("prompt_tokens"),
            "prompt_sha256": data.get("prompt_sha256"),
            "knob_file": env.get("knob_file"),
            "knob_line": env.get("knob_line"),
            "executed_variant_line": env.get("executed_variant_line"),
            "knob_source": env.get("knob_source"),
        }
        rows[pid] = row
        for rep in reps:
            if rep.get("error"):
                deaths.append(
                    {"pid": pid, "rep": rep.get("rep"), "error": rep["error"]}
                )
            delta = rep.get("allocation_failures_delta")
            if not isinstance(delta, (int, float)) or delta != 0:
                counter_failures += 1
            if not isinstance(rep.get("wall_ms"), (int, float)) or not rep.get(
                "wall_unit"
            ):
                counter_failures += 1
    complete = all(
        row["valid"]
        and row["rc"] == 0
        and len(row["reps"]) == 10
        and len(row["walls_ms"]) == 9
        and row["release_knob"] == row["release"]
        and row["wheel_so_md5"] == EXPECTED_SO
        and row["gen8_sha"] == EXPECTED_GEN8
        and row["prompt_tokens"] == 978
        and row["prompt_sha256"] == EXPECTED_PROMPT_SHA
        and row["knob_line"] == 289
        for row in rows.values()
    )
    identity = complete and all(
        row["knob_source"] == "executed_frozen_probe_line_289" for row in rows.values()
    )
    expected_region_keys = {
        (pid, rep, region)
        for pid, _, _, _ in SPECS
        for rep in range(10)
        for region in REGIONS
    }
    actual_region_keys = {
        (record.get("process_id"), record.get("rep"), record.get("region"))
        for record in region_records
    }
    regions_complete = expected_region_keys <= actual_region_keys
    totals = {
        (row["pid"], rep.get("rep")): rep.get("wall_ms")
        for row in rows.values()
        for rep in row["reps"]
        if isinstance(rep.get("wall_ms"), (int, float))
    }
    region_sums = {}
    for record in region_records:
        key = (record.get("process_id"), record.get("rep"))
        if isinstance(record.get("wall_ms"), (int, float)):
            region_sums[key] = region_sums.get(key, 0) + record["wall_ms"]
    ratios = []
    for key, region_sum in region_sums.items():
        total = totals.get(key)
        if isinstance(total, (int, float)) and total > 0:
            ratios.append(100 * region_sum / total)
    max_ratio = max(ratios) if ratios else None
    double_count = max_ratio is not None and max_ratio > 110
    region_summaries = []
    for region in REGIONS:
        differences = []
        on_values = []
        off_values = []
        for pid, release, round_number, _ in SPECS:
            for record in region_records:
                if (
                    record.get("process_id") == pid
                    and record.get("region") == region
                    and not record.get("cold")
                    and isinstance(record.get("wall_ms"), (int, float))
                ):
                    (on_values if release == "1" else off_values).append(
                        record["wall_ms"]
                    )
        for round_number in (1, 2):
            on_pid = next(
                pid
                for pid, release, rnd, _ in SPECS
                if release == "1" and rnd == round_number
            )
            off_pid = next(
                pid
                for pid, release, rnd, _ in SPECS
                if release == "0" and rnd == round_number
            )
            for rep in range(1, 10):
                on = next(
                    (
                        r
                        for r in region_records
                        if r.get("process_id") == on_pid
                        and r.get("rep") == rep
                        and r.get("region") == region
                    ),
                    None,
                )
                off = next(
                    (
                        r
                        for r in region_records
                        if r.get("process_id") == off_pid
                        and r.get("rep") == rep
                        and r.get("region") == region
                    ),
                    None,
                )
                if (
                    on
                    and off
                    and isinstance(on.get("wall_ms"), (int, float))
                    and isinstance(off.get("wall_ms"), (int, float))
                ):
                    differences.append(on["wall_ms"] - off["wall_ms"])
        region_summaries.append(
            {
                "region": region,
                "on_median_ms": median(on_values),
                "off_median_ms": median(off_values),
                "difference_median_ms": median(differences),
                "difference_count": len(differences),
            }
        )
    located = [
        item
        for item in region_summaries
        if isinstance(item["difference_median_ms"], (int, float))
        and item["difference_median_ms"] >= 2
    ]
    if double_count:
        mechanism = "INSTRUMENT_FINDING"
        location = "NOT_PUBLISHED_INSTRUMENT_FINDING"
    elif located:
        mechanism = "WITH_LOCATION"
        location = max(located, key=lambda item: item["difference_median_ms"])["region"]
    else:
        mechanism = "UNPRICED"
        location = "UNPRICED"
    status = (
        "COMPLETE"
        if run_rc == 0
        and complete
        and identity
        and regions_complete
        and not double_count
        and not parse_errors
        and elapsed is not None
        and counter_failures == 0
        else "INSTRUMENT_FINDING"
    )
    third_attempt = "FORBIDDEN" if mechanism == "UNPRICED" else "NOT_ORDERED"
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "mechanism_read": mechanism,
        "location": location,
        "double_count": double_count,
        "max_region_ratio_percent": max_ratio,
        "third_attempt": third_attempt,
        "counter_failures": counter_failures,
        "death_count": len(deaths),
        "deaths": deaths,
        "parse_errors": parse_errors,
        "regions_complete": regions_complete,
        "region_summaries": region_summaries,
        "region_records": region_records,
        "processes": rows,
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R290 prompt-pass cost probe",
        "",
        f"STATUS={status}; MECHANISM={mechanism}; LOCATION={location}; DOUBLE_COUNT={double_count}; DEATHS={len(deaths)}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
        f"ATTEMPT_BUDGET attempts=2 third_attempt={third_attempt}; COUNTER_FAILURES={counter_failures}; MAX_REGION_RATIO_X100={max_ratio}.",
    ]
    for item in region_summaries:
        lines.append(
            "REGION_SUMMARY region={region}; on_median_ms={on}; off_median_ms={off}; difference_median_ms={difference}; count={count}.".format(
                region=item["region"],
                on=item["on_median_ms"],
                off=item["off_median_ms"],
                difference=item["difference_median_ms"],
                count=item["difference_count"],
            )
        )
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; release={row['release']}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; prompt_tokens={row['prompt_tokens']}; prompt_sha256={row['prompt_sha256']}; wheel_so_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; rc={row['rc']}; knob_file={row['knob_file']}; knob_line={row['knob_line']}; executed_variant_line={row['executed_variant_line']}; knob_source={row['knob_source']}."
        )
        for rep in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={rep.get('rep')}; wall_ms={rep.get('wall_ms')}; wall_unit={rep.get('wall_unit')}; allocation_failures_delta={rep.get('allocation_failures_delta')}; error={rep.get('error')}."
            )
    for record in region_records:
        lines.append(
            f"REGION pid={record.get('process_id')}; rep={record.get('rep')}; region={record.get('region')}; wall_ms={record.get('wall_ms')}; wall_unit={record.get('wall_unit')}; release_knob={record.get('release_knob')}."
        )
    for death in deaths:
        lines.append(
            f"DEATH pid={death['pid']}; rep={death['rep']}; error={death['error']}."
        )
    lines.append(
        f"TERMINAL run_rc={run_rc}; milliseconds_primary=true; anchor_math=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    start_match = re.search(r"R279-START .*?record_head=([0-9a-f]+)", session)
    live_match = re.search(r"R279-START .*?live_head=([0-9a-f]+|unknown)", session)
    provenance = {
        "record_head": start_match.group(1) if start_match else "unknown",
        "live_head": live_match.group(1) if live_match else "unknown",
        "expected_wheel_so_md5": EXPECTED_SO,
        "expected_source_frozen_probe_md5": EXPECTED_FROZEN,
        "published_processes": 4,
        "executed_measured_processes": len(rows),
        "reference_phases": 0,
        "composition": "cost_probe_4",
        "active_card_elapsed_s": elapsed,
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
        "".join(f"{md5(path)}  {path.relative_to(out).as_posix()}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R290 prompt-pass cost probe bank\n\nRaw cost-probe attempts are preserved outside this tree. This bank contains content-scrubbed evidence and MD5 records.\n\n"
        + "\n".join(f"- {path.relative_to(out).as_posix()}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "mechanism_read": mechanism,
                "location": location,
                "death_count": len(deaths),
                "counter_failures": counter_failures,
                "active_card_elapsed_s": elapsed,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
