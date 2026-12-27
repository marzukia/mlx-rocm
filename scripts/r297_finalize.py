#!/usr/bin/env python3
"""Finalize the R297 six-face OFF board without percentages or gate words."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from bank_scrub import scrub_bank

EXPECTED_SO = "d69f4b2b0309397d38f26a4fcab4aa26"
EXPECTED_SERVER = "3c1f5c632b780f3ec521526ed8a96f6b"
EXPECTED_GGUF = "638ab78d9a60d636c768b0f0dbf9dcf7"
SPECS = (
    ("r297_gemma_1", "gemma-4-e4b", "0", 1),
    ("r297_llama31_1", "llama31-8b", "0", 2),
    ("r297_llama32_1", "llama32-3b", "0", 3),
    ("r297_mistral_1", "mistral-7b", "0", 4),
    ("r297_nemotron_1", "nemotron-e4b", "0", 5),
    ("r297_qwen35_1", "qwen35-4b", "0", 6),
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


def median(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(values) if values else None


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
        "server_md5": data.get("server_md5"),
        "gguf_md5": data.get("gguf_md5"),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r297_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rc_by_pid = {}
    done = {}
    start = {}
    config = {}
    errors = []
    for line in session.splitlines():
        if line.startswith("R297-PROCESS-DONE "):
            match = re.search(r"pid=(\S+).*? rc=(\d+)", line)
            if match:
                rc_by_pid[match.group(1)] = int(match.group(2))
        elif line.startswith("R297-START "):
            for key in ("record_head", "live_head"):
                match = re.search(r"\b" + key + r"=(\S+)", line)
                if match:
                    start[key] = match.group(1)
        elif line.startswith("R297-DONE "):
            for key in ("active_card_elapsed_s", "run_rc"):
                match = re.search(r"\b" + key + r"=(\d+)", line)
                if match:
                    done[key] = int(match.group(1))
        elif line.startswith("R297-CONFIG "):
            match = re.search(r"\bpr_head=(\S+)", line)
            if match:
                config["pr_head"] = match.group(1)
    rows = {}
    deaths = []
    counter_failures = 0
    for pid, face, release, position in SPECS:
        data = load_json(out / (pid + ".json"))
        reps = data.get("reps") or []
        steady = data.get("steady") or {}
        resolved = resolved_release(out, pid)
        row = {
            "pid": pid,
            "face": face,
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
            "repo_head": data.get("repo_head"),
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
            and isinstance(row["prompt_tokens"], int)
            and row["prompt_tokens"] > 0
            and bool(row["prompt_sha256"])
            and bool(row["gen8_sha"])
            and len(row["gen8_tokens"]) == 8
        )
    start_yardstick = yardstick(out, "start")
    end_yardstick = yardstick(out, "end")
    start_offset = None
    end_offset = None
    if start_yardstick["median_ms"] is not None:
        start_offset = start_yardstick["median_ms"] - 91.267
    if end_yardstick["median_ms"] is not None:
        end_offset = end_yardstick["median_ms"] - 91.393
    yardsticks_valid = all(
        item["status"] == "COMPLETE"
        and item["prompt_tokens"] == 978
        and item["server_md5"] == EXPECTED_SERVER
        and item["gguf_md5"] == EXPECTED_GGUF
        and item["count"] == 10
        for item in (start_yardstick, end_yardstick)
    )
    wall_valid = (
        yardsticks_valid
        and start_offset is not None
        and end_offset is not None
        and abs(start_offset) <= 1.5
        and abs(end_offset) <= 1.5
    )
    snapshots = []
    for line in session.splitlines():
        if line.startswith("R297-HOLDER-SNAPSHOT "):
            try:
                snapshots.append(json.loads(line.split(" ", 1)[1]))
            except ValueError:
                errors.append("holder_snapshot")
    holder_clear = bool(snapshots) and all(
        not item.get("holders") for item in snapshots
    )
    elapsed = done.get("active_card_elapsed_s")
    if (
        run_rc == 0
        and len(rows) == 6
        and all(complete_rows)
        and wall_valid
        and holder_clear
        and not counter_failures
        and not errors
        and elapsed is not None
    ):
        status = "COMPLETE"
    else:
        status = "INSTRUMENT_FINDING"
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "death_count": len(deaths),
        "deaths": deaths,
        "counter_failures": counter_failures,
        "parse_errors": errors,
        "processes": rows,
        "yardstick": {
            "start": start_yardstick,
            "end": end_yardstick,
            "start_offset_vs_noon_ms": start_offset,
            "end_offset_vs_noon_ms": end_offset,
            "wall_column_valid": wall_valid,
        },
        "holder_clear": holder_clear,
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R297 six-face shipped-default board",
        "",
        f"STATUS={status}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}; DEATHS={len(deaths)}; COUNTER_FAILURES={counter_failures}.",
        f"YARDSTICK start_median_ms={start_yardstick['median_ms']}; end_median_ms={end_yardstick['median_ms']}; start_offset_ms={start_offset}; end_offset_ms={end_offset}.",
    ]
    for row in rows.values():
        lines.append(
            f"PROCESS pid={row['pid']}; face={row['face']}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; prompt_tokens={row['prompt_tokens']}; prompt_sha256={row['prompt_sha256']}; wheel_so_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; gen8_tokens={row['gen8_tokens']}; rc={row['rc']}; repo_head={row['repo_head']}; resolved_release={row['resolved_release']}; resolved_release_knob={row['resolved_release_knob']}."
        )
        for rep in row["reps"]:
            lines.append(
                f"REP pid={row['pid']}; rep={rep.get('rep')}; wall_ms={rep.get('wall_ms')}; wall_unit={rep.get('wall_unit')}; allocation_failures_delta={rep.get('allocation_failures_delta')}; error={rep.get('error')}."
            )
    for death in deaths:
        lines.append(
            f"DEATH pid={death['pid']}; rep={death['rep']}; error={death['error']}."
        )
    lines.append(
        f"TERMINAL run_rc={run_rc}; milliseconds_primary=true; anchor_math=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = {
        "record_head": start.get("record_head", "unknown"),
        "live_head": start.get("live_head", "unknown"),
        "pr_head": config.get("pr_head", "unknown"),
        "wheel_so_md5": EXPECTED_SO,
        "published_processes": 6,
        "executed_measured_processes": len(rows),
        "reference_phases": sum(
            item["status"] == "COMPLETE" for item in (start_yardstick, end_yardstick)
        ),
        "composition": "six_faces_off",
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
        "# R297 six-face OFF bank\n\nRaw process, yardstick, driver, and build records are preserved.\n\n"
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
                "active_card_elapsed_s": elapsed,
                "death_count": len(deaths),
                "counter_failures": counter_failures,
            },
            sort_keys=True,
        )
    )
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
