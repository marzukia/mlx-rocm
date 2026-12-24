#!/usr/bin/env python3
"""Finalize R279 with milliseconds, spreads, counts, and no gate wording."""

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

from r284_gate import evaluate as evaluate_r284_gate

EXPECTED_SO = "2c9dfd4e5611b5defd39e3d745d4c95d"
EXPECTED_FROZEN = "827fc065c4d507d7549af16a45b98846"
EXPECTED_SERVER = "3c1f5c632b780f3ec521526ed8a96f6b"
EXPECTED_GGUF = "638ab78d9a60d636c768b0f0dbf9dcf7"
EXPECTED_PHI4_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_PHI4_PROMPT = (
    "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
)
BOARD_FACES = (
    "phi4-mini",
    "gemma-4-e4b",
    "llama31-8b",
    "llama32-3b",
    "mistral-7b",
    "nemotron-e4b",
    "qwen35-4b",
)
LEGACY_FACES = ("mistral-7b", "llama32-3b")
PAIR_SPECS = (
    ("pair_r1_on", "phi4-mini", "1", 1, 1),
    ("pair_r1_off", "phi4-mini", "0", 1, 2),
    ("pair_r2_off", "phi4-mini", "0", 2, 1),
    ("pair_r2_on", "phi4-mini", "1", 2, 2),
    ("pair_r3_on", "phi4-mini", "1", 3, 1),
    ("pair_r3_off", "phi4-mini", "0", 3, 2),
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


def median(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(values) if values else None


def specs():
    result = []
    for pid, face, release, round_number, position in PAIR_SPECS:
        result.append(
            {
                "pid": pid,
                "face": face,
                "release": release,
                "group": "paired",
                "round": round_number,
                "position": position,
            }
        )
    for face in BOARD_FACES:
        for slot in (1, 2, 3):
            result.append(
                {
                    "pid": f"board_{face}_{slot}",
                    "face": face,
                    "release": "1",
                    "group": "board_on",
                    "round": slot,
                    "position": slot,
                }
            )
    for face in LEGACY_FACES:
        for slot in (1, 2, 3):
            result.append(
                {
                    "pid": f"legacy_{face}_{slot}",
                    "face": face,
                    "release": "0",
                    "group": "legacy_off",
                    "round": slot,
                    "position": slot,
                }
            )
    return result


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r279_finalize.py OUT RUN_RC")
    out = Path(sys.argv[1])
    run_rc = int(sys.argv[2])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    rows = {}
    raw_md5 = {}
    for spec in specs():
        pid = spec["pid"]
        data = load_json(out / (pid + ".json"))
        steady = data.get("steady") or {}
        reps = data.get("reps") or []
        match = re.search(
            r"R279-PROCESS-DONE pid=" + re.escape(pid) + r" .*? rc=(\d+)", session
        )
        row = dict(spec)
        row.update(
            {
                "valid": bool(data.get("valid")),
                "rc": int(match.group(1)) if match else -1,
                "median_ms": steady.get("median_ms"),
                "spread_ms": steady.get("spread_ms"),
                "walls_ms": steady.get("walls_ms") or [],
                "reps": reps,
                "gen8_sha": data.get("gen8_sha"),
                "gen8_error": data.get("gen8_error"),
                "wheel_so_md5": data.get("wheel_so_md5"),
                "release_knob": data.get("release_knob"),
                "prompt_tokens": data.get("prompt_tokens"),
                "prompt_sha256": data.get("prompt_sha256"),
            }
        )
        rows[pid] = row
        for relative in (pid + ".json", pid + "/process.log"):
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
        and row["release_knob"] == row["release"]
        and row["wheel_so_md5"] == EXPECTED_SO
        for row in rows.values()
    )
    identity = complete and all(row["gen8_sha"] for row in rows.values())
    phi4_rows = [row for row in rows.values() if row["face"] == "phi4-mini"]
    identity = identity and all(
        row["gen8_sha"] == EXPECTED_PHI4_GEN8
        and row["prompt_tokens"] == 978
        and row["prompt_sha256"] == EXPECTED_PHI4_PROMPT
        for row in phi4_rows
    )
    snapshots = []
    for line in session.splitlines():
        if line.startswith("R279-HOLDER-SNAPSHOT "):
            try:
                snapshots.append(json.loads(line.split(" ", 1)[1]))
            except ValueError:
                pass
    holder_status = (
        "CLEAR"
        if snapshots and all(not (item.get("holders") or []) for item in snapshots)
        else "CONTAMINATED_FOR_CLASS_PRICING"
    )
    probe_status = (
        "PRESENT"
        if "R279-HOST " in session
        and "R279-DEVICE " in session
        and "R279-HOST-ABORT" not in session
        and "R268-PROBE-ABORT" not in session
        else "MISSING"
    )
    yardsticks = {}
    for phase in ("start", "end"):
        result = load_json(out / f"yardstick_{phase}" / "result.json")
        result["raw_file_md5"] = (
            md5(out / f"yardstick_{phase}" / "result.json")
            if (out / f"yardstick_{phase}" / "result.json").exists()
            else None
        )
        yardsticks[phase] = result
    yardstick_valid = all(
        result.get("status") == "COMPLETE"
        and result.get("prompt_tokens") == 978
        and result.get("server_md5") == EXPECTED_SERVER
        and result.get("gguf_md5") == EXPECTED_GGUF
        and len(result.get("walls_ms") or []) == 10
        for result in yardsticks.values()
    )
    noon = (91.267, 91.393)
    yardstick_deltas = {}
    comparable = yardstick_valid
    for phase, result in yardsticks.items():
        value = result.get("median_ms")
        if not isinstance(value, (int, float)):
            comparable = False
            continue
        delta = min(abs(value - target) for target in noon)
        yardstick_deltas[phase] = delta
        if delta > 1.5:
            comparable = False
    yardstick_read = (
        "COMPARABLE_TO_NOON"
        if comparable
        else ("SESSION_SHIFT" if yardstick_valid else "MISSING")
    )
    instrument_complete = (
        run_rc == 0
        and complete
        and identity
        and holder_status == "CLEAR"
        and probe_status == "PRESENT"
        and yardstick_valid
    )
    status = (
        "INSTRUMENT_FINDING"
        if not instrument_complete
        else (
            "COMPLETE"
            if yardstick_read == "COMPARABLE_TO_NOON"
            else "COMPLETE_SESSION_SHIFT"
        )
    )
    deaths = []
    for row in rows.values():
        for rep in row["reps"]:
            if rep.get("error"):
                deaths.append(
                    {
                        "pid": row["pid"],
                        "face": row["face"],
                        "rep": rep.get("rep"),
                        "requested_allocation_bytes": rep.get(
                            "requested_allocation_bytes"
                        ),
                        "error": rep.get("error"),
                    }
                )
    reproduction = []
    for group, release in (("board_on", "1"), ("legacy_off", "0")):
        faces = BOARD_FACES if group == "board_on" else LEGACY_FACES
        for face in faces:
            group_rows = [
                row
                for row in rows.values()
                if row["group"] == group and row["face"] == face
            ]
            values = [
                row["median_ms"]
                for row in group_rows
                if isinstance(row["median_ms"], (int, float))
            ]
            spread = max(values) - min(values) if len(values) > 1 else None
            reproduction.append(
                {
                    "group": group,
                    "face": face,
                    "release": release,
                    "medians_ms": values,
                    "spread_ms": spread,
                    "count": len(values),
                    "read": (
                        "UNRESOLVED"
                        if len(values) < 3 or (spread is not None and spread > 2.11)
                        else "REPRODUCED"
                    ),
                }
            )
    paired = {
        "rounds": [],
        "contrast_ms": None,
        "contrast_sem_ms": None,
        "untouched_on_sem_ms": None,
        "position_term_ms": None,
        "position_sem_ms": None,
        "read": "MISSING",
    }
    contrasts = []
    on_medians = []
    position_contrasts = []
    for round_number in (1, 2, 3):
        round_rows = [
            row
            for row in rows.values()
            if row["group"] == "paired" and row["round"] == round_number
        ]
        on = next((row for row in round_rows if row["release"] == "1"), None)
        off = next((row for row in round_rows if row["release"] == "0"), None)
        if (
            on
            and off
            and isinstance(on["median_ms"], (int, float))
            and isinstance(off["median_ms"], (int, float))
        ):
            contrast = on["median_ms"] - off["median_ms"]
            contrasts.append(contrast)
            on_medians.append(on["median_ms"])
            first = min(round_rows, key=lambda row: row["position"])
            second = max(round_rows, key=lambda row: row["position"])
            if isinstance(first["median_ms"], (int, float)) and isinstance(
                second["median_ms"], (int, float)
            ):
                position_contrasts.append(first["median_ms"] - second["median_ms"])
            paired["rounds"].append(
                {
                    "round": round_number,
                    "on_median_ms": on["median_ms"],
                    "off_median_ms": off["median_ms"],
                    "on_minus_off_ms": contrast,
                }
            )
    if contrasts:
        paired["contrast_ms"] = statistics.mean(contrasts)
        paired["contrast_sem_ms"] = sem(contrasts)
        paired["untouched_on_sem_ms"] = sem(on_medians)
        paired["position_term_ms"] = (
            statistics.mean(position_contrasts) if position_contrasts else None
        )
        paired["position_sem_ms"] = (
            sem(position_contrasts) if position_contrasts else None
        )
        paired["read"] = (
            "ABOVE_2SE"
            if abs(paired["contrast_ms"]) > 2 * paired["untouched_on_sem_ms"]
            else "WITHIN_2SE"
        )
    elapsed_match = re.search(r"R279-DONE .*active_card_elapsed_s=(\d+)", session)
    elapsed = int(elapsed_match.group(1)) if elapsed_match else None
    analysis = {
        "status": status,
        "run_rc": run_rc,
        "active_card_elapsed_s": elapsed,
        "complete": complete,
        "identity": "MATCH" if identity else "MISMATCH",
        "holder_status": holder_status,
        "probe_status": probe_status,
        "yardstick_valid": yardstick_valid,
        "yardstick_read": yardstick_read,
        "yardstick": yardsticks,
        "yardstick_noon_delta_ms": yardstick_deltas,
        "paired": paired,
        "reproduction": reproduction,
        "deaths": deaths,
        "death_count": len(deaths),
        "processes": rows,
        "holder_snapshots": snapshots,
        "raw_file_md5": raw_md5,
        "anchor_math": "not_computed",
    }
    lines = [
        "# R279 answer-key-region board terminal",
        "",
        f"STATUS={status}; YARDSTICK={yardstick_read}; HOLDER={holder_status}; PROBE={probe_status}; IDENTITY={'MATCH' if identity else 'MISMATCH'}; DEATHS={len(deaths)}.",
        f"SESSION active_card_elapsed_s={elapsed} run_rc={run_rc}.",
    ]
    for phase, result in yardsticks.items():
        lines.append(
            f"YARDSTICK phase={phase}; median_ms={result.get('median_ms')}; spread_ms={result.get('spread_ms')}; count={len(result.get('walls_ms') or [])}; noon_delta_ms={yardstick_deltas.get(phase)}."
        )
    lines.append(
        f"PAIRED contrast_ms={paired['contrast_ms']}; contrast_sem_ms={paired['contrast_sem_ms']}; untouched_on_sem_ms={paired['untouched_on_sem_ms']}; position_term_ms={paired['position_term_ms']}; position_sem_ms={paired['position_sem_ms']}; read={paired['read']}."
    )
    for item in reproduction:
        lines.append(
            f"REPRO group={item['group']}; face={item['face']}; release={item['release']}; medians_ms={json.dumps(item['medians_ms'])}; spread_ms={item['spread_ms']}; count={item['count']}; read={item['read']}."
        )
    for pid, row in rows.items():
        lines.append(
            f"PROCESS pid={pid}; face={row['face']}; release={row['release']}; median_ms={row['median_ms']}; spread_ms={row['spread_ms']}; prompt_tokens={row['prompt_tokens']}; prompt_sha256={row['prompt_sha256']}; wheel_so_md5={row['wheel_so_md5']}; gen8_digest={row['gen8_sha']}; rc={row['rc']}."
        )
        for rep in row["reps"]:
            lines.append(
                f"REP pid={pid}; rep={rep.get('rep')}; wall_ms={rep.get('wall_ms')}; wall_unit={rep.get('wall_unit')}; free_before_bytes={rep.get('free_card_memory_before_bytes')}; free_after_bytes={rep.get('free_card_memory_after_bytes')}; allocation_failures_delta={rep.get('allocation_failures_delta')}; requested_allocation_bytes={rep.get('requested_allocation_bytes')}; error={rep.get('error')}."
            )
    for death in deaths:
        lines.append(
            f"DEATH pid={death['pid']}; face={death['face']}; rep={death['rep']}; requested_allocation_bytes={death['requested_allocation_bytes']}; error={death['error']}."
        )
    lines.append("HOLDER_SNAPSHOTS " + json.dumps(snapshots, sort_keys=True))
    lines.append(
        f"TERMINAL run_rc={run_rc}; milliseconds_primary=true; anchor_math=not_computed."
    )
    terminal_text = "\n".join(lines) + "\n"
    gate_failures = evaluate_r284_gate(analysis, terminal_text)
    gate_read = "UNRESOLVED" if gate_failures else "PASS"
    if gate_failures:
        status = "UNRESOLVED"
        lines = [
            re.sub(r"median_ms=[^;]+", "median_ms=UNRESOLVED", line) for line in lines
        ]
        lines = [
            re.sub(r"medians_ms=\[[^\]]*\]", "medians_ms=UNRESOLVED", line)
            for line in lines
        ]
        gate_lines = [
            "GATE read=UNRESOLVED " + json.dumps(failure, sort_keys=True)
            for failure in gate_failures
        ]
        lines[3:3] = gate_lines
    else:
        lines.insert(3, "GATE read=PASS")
    analysis["status"] = status
    analysis["gate_read"] = gate_read
    analysis["gate_failures"] = gate_failures
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    start_match = re.search(r"R279-START .*?record_head=([0-9a-f]+)", session)
    live_match = re.search(r"R279-START .*?live_head=([0-9a-f]+|unknown)", session)
    provenance = {
        "record_head": start_match.group(1) if start_match else "unknown",
        "live_head": live_match.group(1) if live_match else "unknown",
        "expected_wheel_so_md5": EXPECTED_SO,
        "expected_frozen_probe_md5": EXPECTED_FROZEN,
        "expected_reference_server_md5": EXPECTED_SERVER,
        "expected_gguf_md5": EXPECTED_GGUF,
        "published_processes": 33,
        "executed_measured_processes": len(rows),
        "reference_phases": 2,
        "composition": "paired_6+board_on_21+legacy_off_6",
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
        "# R279 answer-key-region board bank\n\nRaw attempts are preserved outside this tree. This bank contains scrubbed summaries and raw-file MD5 evidence.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "yardstick_read": yardstick_read,
                "paired_read": paired["read"],
                "death_count": len(deaths),
                "active_card_elapsed_s": elapsed,
                "gate_read": gate_read,
            },
            sort_keys=True,
        )
    )
    return (
        0
        if not gate_failures and status in {"COMPLETE", "COMPLETE_SESSION_SHIFT"}
        else 2
    )


if __name__ == "__main__":
    sys.exit(main())
