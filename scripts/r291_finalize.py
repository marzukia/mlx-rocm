#!/usr/bin/env python3
"""Finalize R291 two-wheel answer attribution without a percentage or gate word."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

PR_SO = "637ff91e27b1ed966bec41335bd6e674"
CAND_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
PHI_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
Q_CANDIDATE_GEN8 = "692de18e769cf3184c407587afd1dc60b7fbf6038d25d58418edb78f1966d373"
Q_PIN_GEN8 = "eed7f4d0a40320b6510af287af01b906c4c7133ce9e672c8c969f794f66ea5df"
PHI_PROMPT = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
Q_PROMPT = "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6"
SPECS = (
    ("pr_phi_1", "phi4-mini", "pr", "1", 1),
    ("cand_phi_1", "phi4-mini", "candidate", "1", 2),
    ("pr_q_1", "qwen35-4b", "pr", "1", 3),
    ("cand_q_1", "qwen35-4b", "candidate", "1", 4),
    ("pr_q_2", "qwen35-4b", "pr", "1", 5),
    ("cand_q_2", "qwen35-4b", "candidate", "1", 6),
    ("pr_q_3", "qwen35-4b", "pr", "1", 7),
    ("cand_q_3", "qwen35-4b", "candidate", "1", 8),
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


def preserve_finalizer_attempt(out):
    backup = out / "finalizer-attempt1"
    if backup.exists():
        return
    backup.mkdir()
    for name in (
        "analysis.json",
        "terminal.md",
        "provenance.json",
        "MANIFEST.md",
        "MD5SUMS",
    ):
        source = out / name
        if source.exists():
            source.rename(backup / name)


def parse_session(session):
    rc_by_pid = {}
    env_by_pid = {}
    parse_errors = []
    start = {}
    done = {}
    for line in session.splitlines():
        if line.startswith("R291-PROCESS-DONE "):
            match = re.search(r"pid=(\S+).*? rc=(\d+)", line)
            if match:
                rc_by_pid[match.group(1)] = int(match.group(2))
        elif line.startswith("R269-ENV "):
            try:
                env = json.loads(line.split(" ", 1)[1])
                env_by_pid[env.get("process_id", "unknown")] = env
            except ValueError:
                parse_errors.append("R269-ENV")
        elif line.startswith("R291-START "):
            for key in ("record_head", "live_head"):
                match = re.search(r"\b" + key + r"=(\S+)", line)
                if match:
                    start[key] = match.group(1)
        elif line.startswith("R291-DONE "):
            for key in ("active_card_elapsed_s", "run_rc"):
                match = re.search(r"\b" + key + r"=(\d+)", line)
                if match:
                    done[key] = int(match.group(1))
    return rc_by_pid, env_by_pid, parse_errors, start, done


def yardstick(out, phase):
    data = load_json(out / ("yardstick_" + phase) / "result.json")
    walls = data.get("walls_ms") or []
    value = median(walls)
    return {
        "phase": phase,
        "median_ms": value,
        "spread_ms": data.get("spread_ms"),
        "count": len(walls),
        "prompt_tokens": data.get("prompt_tokens"),
        "prompt_sha256": data.get("prompt_sha256"),
        "status": data.get("status", "MISSING"),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r291_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    preserve_finalizer_attempt(out)
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rc_by_pid, env_by_pid, parse_errors, start, done = parse_session(session)
    rows = {}
    deaths = []
    counter_failures = 0
    for pid, face, wheel, release, position in SPECS:
        data = load_json(out / (pid + ".json"))
        reps = data.get("reps") or []
        steady = data.get("steady") or {}
        env = env_by_pid.get(pid, {})
        expected_so = PR_SO if wheel == "pr" else CAND_SO
        expected_prompt = PHI_PROMPT if face == "phi4-mini" else Q_PROMPT
        expected_tokens = 978 if face == "phi4-mini" else 1005
        row = {
            "pid": pid,
            "face": face,
            "wheel": wheel,
            "release": release,
            "position": position,
            "valid": bool(data.get("valid")),
            "rc": rc_by_pid.get(pid, -1),
            "median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "walls_ms": steady.get("walls_ms") or [],
            "reps": reps,
            "gen8_sha": data.get("gen8_sha"),
            "gen8_tokens": data.get("gen8_tokens") or [],
            "gen8_error": data.get("gen8_error"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "release_knob": data.get("release_knob"),
            "prompt_tokens": data.get("prompt_tokens"),
            "prompt_sha256": data.get("prompt_sha256"),
            "repo_head": data.get("repo_head") or env.get("repo_head"),
            "device": data.get("device") or env.get("device"),
            "expected_wheel_so_md5": expected_so,
            "expected_prompt_sha256": expected_prompt,
            "expected_prompt_tokens": expected_tokens,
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
    for pid, row in rows.items():
        expected_gen8 = PHI_GEN8 if row["face"] == "phi4-mini" else None
        complete_rows.append(
            row["valid"]
            and row["rc"] == 0
            and len(row["reps"]) == 10
            and len(row["walls_ms"]) == 9
            and row["release_knob"] == row["release"]
            and row["wheel_so_md5"] == row["expected_wheel_so_md5"]
            and row["prompt_tokens"] == row["expected_prompt_tokens"]
            and row["prompt_sha256"] == row["expected_prompt_sha256"]
            and bool(row["gen8_sha"])
            and len(row["gen8_tokens"]) == 8
            and (expected_gen8 is None or row["gen8_sha"] == expected_gen8)
        )
    all_processes_complete = all(complete_rows) and len(rows) == 8
    phi_rows = [row for row in rows.values() if row["face"] == "phi4-mini"]
    phi_control_ok = len(phi_rows) == 2 and all(
        row["gen8_sha"] == PHI_GEN8
        and row["wheel_so_md5"] == row["expected_wheel_so_md5"]
        for row in phi_rows
    )
    q_rows = [row for row in rows.values() if row["face"] == "qwen35-4b"]
    pr_q = [row for row in q_rows if row["wheel"] == "pr"]
    cand_q = [row for row in q_rows if row["wheel"] == "candidate"]
    pr_digests = sorted({row["gen8_sha"] for row in pr_q if row["gen8_sha"]})
    cand_digests = sorted({row["gen8_sha"] for row in cand_q if row["gen8_sha"]})
    if len(pr_digests) == 1 and pr_digests[0] == Q_CANDIDATE_GEN8:
        read_a = "PIN_STALE_CHANGE_EXONERATED"
    elif (
        len(pr_digests) == 1
        and pr_digests[0] == Q_PIN_GEN8
        and len(cand_digests) == 1
        and cand_digests[0] == Q_CANDIDATE_GEN8
    ):
        read_a = "CHANGE_MOVED_OUTPUT"
    elif len(pr_digests) == 1 and pr_digests[0] not in {Q_PIN_GEN8, Q_CANDIDATE_GEN8}:
        read_a = "PIN_STALE_AND_CHANGE_MOVED"
    else:
        read_a = "UNRESOLVED"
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
    elapsed = done.get("active_card_elapsed_s")
    if not phi_control_ok:
        status = "VOID_WHEEL_IDENTITY"
    elif (
        run_rc != 0
        or not all_processes_complete
        or not wall_valid
        or parse_errors
        or counter_failures
        or elapsed is None
    ):
        status = "INSTRUMENT_FINDING"
    else:
        status = "COMPLETE"
    scripts = Path(__file__).resolve().parent
    instrument_md5 = {}
    for name in (
        "r291_run.sh",
        "r291_observer.py",
        "r291_finalize.py",
        "r279_wrapper.py",
        "r279_yardstick.py",
    ):
        path = scripts / name
        instrument_md5[name] = md5(path) if path.exists() else "missing"
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "fixed_reads": {
            "read_a": read_a,
            "read_b": (
                "CHANGE_MOVED_OUTPUT"
                if read_a == "CHANGE_MOVED_OUTPUT"
                else "NOT_SELECTED"
            ),
            "read_c": (
                "PIN_STALE_AND_CHANGE_MOVED"
                if read_a == "PIN_STALE_AND_CHANGE_MOVED"
                else "NOT_SELECTED"
            ),
            "read_d": "IDENTITY_CONTROL_MATCH" if phi_control_ok else "VOID",
            "wall_column": "COMPARABLE_TO_NOON" if wall_valid else "INVALID",
        },
        "pr_qwen35_gen8_digests": pr_digests,
        "candidate_qwen35_gen8_digests": cand_digests,
        "phi4_control_digests": [row["gen8_sha"] for row in phi_rows],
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
        "instrument_md5": instrument_md5,
        "anchor_math": "not_computed",
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R291 two-wheel answer attribution",
        "",
        f"STATUS={status}; READ_A={read_a}; READ_D={analysis['fixed_reads']['read_d']}; WALL_COLUMN={analysis['fixed_reads']['wall_column']}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}; DEATHS={len(deaths)}; COUNTER_FAILURES={counter_failures}.",
        f"YARDSTICK start_median_ms={start_yardstick['median_ms']}; end_median_ms={end_yardstick['median_ms']}; start_offset_ms={start_offset}; end_offset_ms={end_offset}.",
        f"DIGESTS pr_qwen35={pr_digests}; candidate_qwen35={cand_digests}; phi4_control={analysis['fixed_reads']['read_d']}.",
    ]
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; face={row['face']}; wheel={row['wheel']}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; prompt_tokens={row['prompt_tokens']}; prompt_sha256={row['prompt_sha256']}; wheel_so_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; gen8_tokens={row['gen8_tokens']}; rc={row['rc']}; repo_head={row['repo_head']}."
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
        f"TERMINAL run_rc={run_rc}; milliseconds_primary=true; anchor_math=not_computed."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    provenance = {
        "record_head": start.get("record_head", "unknown"),
        "live_head": start.get("live_head", "unknown"),
        "expected_wheel_so_md5": {"pull_request": PR_SO, "candidate": CAND_SO},
        "published_processes": 8,
        "executed_measured_processes": len(rows),
        "reference_phases": sum(
            1
            for item in (start_yardstick, end_yardstick)
            if item["status"] == "COMPLETE"
        ),
        "composition": "qwen35_6+phi4_2",
        "active_card_elapsed_s": elapsed,
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    manifest_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.relative_to(out).as_posix()
        not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )
    (out / "MANIFEST.md").write_text(
        "# R291 two-wheel answer attribution bank\n\nRaw process attempts are preserved in this bank. Driver and launcher copies are in driver/ with MD5 records. Finalizer artifacts are in finalizer-attempt1/.\n\n"
        + "\n".join(f"- {path.relative_to(out).as_posix()}" for path in manifest_files)
        + "\n"
    )
    checksum_files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.relative_to(out).as_posix()
        not in {"MD5SUMS", "FILE-COUNT.txt", "finalize.log"}
    )
    (out / "MD5SUMS").write_text(
        "".join(
            f"{md5(path)}  {path.relative_to(out).as_posix()}\n"
            for path in checksum_files
        )
    )
    tracked_files = len(checksum_files) + 3
    (out / "FILE-COUNT.txt").write_text(
        f"tracked_files={tracked_files}\nmd5_verified_files={len(checksum_files)}\nmanifest_listed_files={len(manifest_files)}\nexcluded_files=MD5SUMS,FILE-COUNT.txt,finalize.log\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "read_a": read_a,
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
