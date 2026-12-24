#!/usr/bin/env python3
"""Finalize R294 leg 2 without a percentage or gate word."""

import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

from bank_scrub import scrub_bank

EXPECTED_SO = "d69f4b2b0309397d38f26a4fcab4aa26"
EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_PROMPT = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_PR_HEAD = "ec9afe467ae670fef79f32ec77b04b861336b49a"
SPECS = (("pr_phi_1", "1", 1), ("pr_phi_2", "1", 2), ("pr_phi_3", "1", 3))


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


def parse_session(session):
    rc_by_pid = {}
    env_by_pid = {}
    start = {}
    done = {}
    config = {}
    errors = []
    for line in session.splitlines():
        if line.startswith("R294-PROCESS-DONE "):
            match = re.search(r"pid=(\S+).*? rc=(\d+)", line)
            if match:
                rc_by_pid[match.group(1)] = int(match.group(2))
        elif line.startswith("R269-ENV "):
            try:
                env = json.loads(line.split(" ", 1)[1])
                env_by_pid[env.get("process_id", "unknown")] = env
            except ValueError:
                errors.append("R269-ENV")
        elif line.startswith("R294-START "):
            for key in ("record_head", "live_head"):
                match = re.search(r"\b" + key + r"=(\S+)", line)
                if match:
                    start[key] = match.group(1)
        elif line.startswith("R294-DONE "):
            for key in ("active_card_elapsed_s", "run_rc"):
                match = re.search(r"\b" + key + r"=(\d+)", line)
                if match:
                    done[key] = int(match.group(1))
        elif line.startswith("R294-CONFIG "):
            match = re.search(r"\bpr_head=(\S+)", line)
            if match:
                config["pr_head"] = match.group(1)
    return rc_by_pid, env_by_pid, start, done, config, errors


def configured_specs():
    raw = os.environ.get("R294_SPECS")
    if not raw:
        return SPECS
    parsed = []
    for item in raw.split():
        parts = item.split(":")
        if len(parts) != 5:
            raise RuntimeError(f"invalid R294 process spec: {item}")
        parsed.append((parts[0], parts[3], int(parts[4])))
    return tuple(parsed)


def resolved_release(out, pid):
    path = out / pid / "process.log"
    if not path.exists():
        return None, None
    matches = re.findall(
        r"P7-PREFILL-CACHE-RELEASE resolved=(ON|OFF) knob=([01])",
        path.read_text(errors="replace"),
    )
    return matches[-1] if matches else (None, None)


def yardstick(out, phase):
    data = load_json(out / ("yardstick_" + phase) / "result.json")
    walls = data.get("walls_ms") or []
    return {
        "phase": phase,
        "status": data.get("status", "MISSING"),
        "median_ms": median(walls),
        "spread_ms": data.get("spread_ms"),
        "count": len(walls),
        "prompt_tokens": data.get("prompt_tokens"),
        "prompt_sha256": data.get("prompt_sha256"),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r294_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rc_by_pid, env_by_pid, start, done, config, parse_errors = parse_session(session)
    rows = {}
    deaths = []
    counter_failures = 0
    for pid, release, position in configured_specs():
        data = load_json(out / (pid + ".json"))
        reps = data.get("reps") or []
        steady = data.get("steady") or {}
        env = env_by_pid.get(pid, {})
        resolved = resolved_release(out, pid)
        row = {
            "pid": pid,
            "position": position,
            "release": release,
            "valid": bool(data.get("valid")),
            "rc": rc_by_pid.get(pid, -1),
            "median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "walls_ms": steady.get("walls_ms") or [],
            "reps": reps,
            "gen8_sha": data.get("gen8_sha"),
            "gen8_tokens": data.get("gen8_tokens") or [],
            "wheel_so_md5": data.get("wheel_so_md5"),
            "release_knob": data.get("release_knob"),
            "resolved_release": resolved[0],
            "resolved_release_knob": resolved[1],
            "prompt_tokens": data.get("prompt_tokens"),
            "prompt_sha256": data.get("prompt_sha256"),
            "repo_head": data.get("repo_head") or env.get("repo_head"),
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
    complete_rows = []
    for row in rows.values():
        complete_rows.append(
            row["valid"]
            and row["rc"] == 0
            and len(row["reps"]) == 10
            and len(row["walls_ms"]) == 9
            and row["release_knob"] == row["release"]
            and row["resolved_release_knob"] == row["release"]
            and row["wheel_so_md5"] == EXPECTED_SO
            and row["prompt_tokens"] == 978
            and row["prompt_sha256"] == EXPECTED_PROMPT
            and row["gen8_sha"] == EXPECTED_GEN8
            and len(row["gen8_tokens"]) == 8
        )
    all_complete = len(rows) == 3 and all(complete_rows)
    start_yardstick = yardstick(out, "start")
    end_yardstick = yardstick(out, "end")
    start_offset = None
    end_offset = None
    if start_yardstick["median_ms"] is not None:
        start_offset = start_yardstick["median_ms"] - 91.267
    if end_yardstick["median_ms"] is not None:
        end_offset = end_yardstick["median_ms"] - 91.393
    wall_valid = (
        start_offset is not None
        and end_offset is not None
        and abs(start_offset) <= 1.5
        and abs(end_offset) <= 1.5
    )
    process_medians = [
        row["median_ms"]
        for row in rows.values()
        if isinstance(row["median_ms"], (int, float))
    ]
    aggregate = median(process_medians)
    reproduction_delta = aggregate - 115.7883 if aggregate is not None else None
    reproduction_band = (
        reproduction_delta is not None and abs(reproduction_delta) <= 0.52
    )
    digest_ok = all(row["gen8_sha"] == EXPECTED_GEN8 for row in rows.values())
    elapsed = done.get("active_card_elapsed_s")
    if not digest_ok:
        status = "VOID_WHEEL_IDENTITY"
    elif (
        run_rc != 0
        or not all_complete
        or not wall_valid
        or parse_errors
        or counter_failures
        or elapsed is None
    ):
        status = "INSTRUMENT_FINDING"
    else:
        status = "COMPLETE"
    build = {}
    build_path = out / "build" / "r294-build-session.env"
    if build_path.exists():
        for line in build_path.read_text(errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                build[key] = value
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "fixed_reads": {
            "reproduction": (
                "REPRODUCES_CANDIDATE" if reproduction_band else "NEW_PR_NUMBER"
            ),
            "wheel_identity": "IDENTITY_CONTROL_MATCH" if digest_ok else "VOID",
            "wall_column": "COMPARABLE_TO_NOON" if wall_valid else "INVALID",
        },
        "aggregate_median_ms": aggregate,
        "candidate_reference_ms": 115.7883,
        "reproduction_delta_ms": reproduction_delta,
        "reproduction_band_ms": 0.52,
        "reproduction_band_provenance": "cross-session REMOVED state wander; 2.11 ms is within-session between-process spread",
        "yardstick": {
            "start": start_yardstick,
            "end": end_yardstick,
            "start_offset_vs_noon_ms": start_offset,
            "end_offset_vs_noon_ms": end_offset,
            "wall_column_valid": wall_valid,
        },
        "death_count": len(deaths),
        "deaths": deaths,
        "counter_failures": counter_failures,
        "parse_errors": parse_errors,
        "processes": rows,
        "build": build,
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R294 leg 2 moved-PR-wheel measurement",
        "",
        f"STATUS={status}; REPRODUCTION={analysis['fixed_reads']['reproduction']}; WHEEL_IDENTITY={analysis['fixed_reads']['wheel_identity']}; WALL_COLUMN={analysis['fixed_reads']['wall_column']}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}; DEATHS={len(deaths)}; COUNTER_FAILURES={counter_failures}.",
        f"MEASUREMENT aggregate_median_ms={aggregate}; candidate_reference_ms=115.7883; reproduction_delta_ms={reproduction_delta}; cross_session_band_ms=0.52; within_session_spread_band_ms=2.11.",
        f"YARDSTICK start_median_ms={start_yardstick['median_ms']}; end_median_ms={end_yardstick['median_ms']}; start_offset_ms={start_offset}; end_offset_ms={end_offset}.",
    ]
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; prompt_tokens={row['prompt_tokens']}; prompt_sha256={row['prompt_sha256']}; wheel_so_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; gen8_tokens={row['gen8_tokens']}; rc={row['rc']}; repo_head={row['repo_head']}; resolved_release={row['resolved_release']}; resolved_release_knob={row['resolved_release_knob']}."
        )
        for rep in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={rep.get('rep')}; wall_ms={rep.get('wall_ms')}; wall_unit={rep.get('wall_unit')}; allocation_failures_delta={rep.get('allocation_failures_delta')}; error={rep.get('error')}."
            )
    for death in deaths:
        lines.append(
            f"DEATH pid={death['pid']}; rep={death['rep']}; error={death['error']}."
        )
    lines.append(
        "TERMINAL run_rc=%s; milliseconds_primary=true; anchor_math=not_computed."
        % run_rc
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = {
        "record_head": start.get("record_head", "unknown"),
        "live_head": start.get("live_head", "unknown"),
        "pr_head": config.get("pr_head", EXPECTED_PR_HEAD),
        "expected_pr_head": EXPECTED_PR_HEAD,
        "wheel_so_md5": EXPECTED_SO,
        "generate_md5": build.get("generate_md5", "unknown"),
        "cache_md5": build.get("cache_md5", "unknown"),
        "published_processes": 3,
        "executed_measured_processes": len(rows),
        "reference_phases": sum(
            1
            for item in (start_yardstick, end_yardstick)
            if item["status"] == "COMPLETE"
        ),
        "composition": "phi4_3",
        "active_card_elapsed_s": elapsed,
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    scrub = scrub_bank(out)
    with (out / "terminal.md").open("a") as handle:
        handle.write(
            f"TREE_SCOPE occurrences={scrub['tree_scope']['occurrences']}; files={scrub['tree_scope']['files']}; scrubbed_files={len(scrub['changes'])}.\n"
        )
    manifest_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name
        not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MANIFEST.md").write_text(
        "# R294 leg 2 bank\n\nRaw process and build records are preserved. Driver, launcher, and build copies carry MD5 records.\n\n"
        + "\n".join(f"- {path.relative_to(out).as_posix()}" for path in manifest_files)
        + "\n"
    )
    checksum_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MD5SUMS").write_text(
        "".join(
            f"{md5(path)}  {path.relative_to(out).as_posix()}\n"
            for path in checksum_files
        )
    )
    (out / "FILE-COUNT.txt").write_text(
        f"tracked_files={len(checksum_files) + 3}\n"
        f"md5_verified_files={len(checksum_files)}\n"
        f"manifest_listed_files={len(manifest_files)}\n"
        "excluded_files=MD5SUMS,FILE-COUNT.txt,finalize.log\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "reproduction": analysis["fixed_reads"]["reproduction"],
                "aggregate_median_ms": aggregate,
                "death_count": len(deaths),
                "active_card_elapsed_s": elapsed,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
