#!/usr/bin/env python3
# ruff: noqa: UP031
"""Round 30b offline prompt-arm table and conditional grid fit."""

import hashlib
import itertools
import json
import os
import re
import statistics
import sys
from pathlib import Path

from r29a2_analyze import fit_walls, relative_range

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
EXPECTED_FULL_PROMPT_SHA = (
    "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
)
ARM_NAMES = (
    "489-cut",
    "489-reversed",
    "489-shuffled",
    "488",
    "490",
    "366",
    "610",
    "732",
    "977",
)
GRID_T = (122, 244, 366, 489, 610, 732, 977, 978)
STATE_REL_TOLERANCE = 0.05
SLOW_MS = 250.0


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("probe_md5", "R30B_PROBE"),
        ("analyze_md5", "R30B_ANALYZE"),
        ("fit_lib_md5", "R30B_FIT_LIB"),
        ("wheel_so_md5", "R30B_SO"),
        ("prompt_md5", "R30B_PROMPT"),
        ("reference_md5", "R30B_REFERENCE"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R30B-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R30B-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 30b terminal",
        "",
        "Provenance: probe_md5={}; analyze_md5={}; fit_lib_md5={}; wheel_so_md5={}; prompt_md5={}; reference_md5={}. State label=cache-warm; default pin; one process.".format(
            *tuple(
                prov.get(k, "missing")
                for k in (
                    "probe_md5",
                    "analyze_md5",
                    "fit_lib_md5",
                    "wheel_so_md5",
                    "prompt_md5",
                    "reference_md5",
                )
            )
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
    ]
    for arm in result.get("arms", []):
        lines.append(
            "ARM %s N=%d form=%s prompt_sha256=%s n=%d median_ms=%s spread_ms=%s evictions=%s active_before_relative_range=%s state_diverged=%s."
            % (
                arm["name"],
                arm["N"],
                arm["form"],
                arm["prompt_sha256"],
                arm["n"],
                arm["median_ms"],
                arm["spread_ms"],
                arm["evictions"],
                arm["active_before_relative_range"],
                arm["state_diverged"],
            )
        )
        lines.append("ARM_WALLS {} walls_ms={}.".format(arm["name"], arm["walls_ms"]))
    if "position_term_P_ms" in result:
        lines.append(
            "POSITION_TERM P_ms={}; per_arm={}; definition=mean(last-round mean wall minus first-round mean wall within each arm).".format(
                result["position_term_P_ms"], result.get("position_per_arm_ms")
            )
        )
    if result.get("grid"):
        lines.append("GRID TABLE (ms): {}.".format(result["grid"]))
    if result.get("fit"):
        fit = result["fit"]
        lines.append(
            "FIT_GRID: c0_ms={:.6f}; c1={:.9f}; c2={:.12f}; relative_se={}; control_pass={}; c0_nonnegative={}; monotonic={}.".format(
                fit["c0_ms"],
                fit["c1_ms_per_token"],
                fit["c2_ms_per_token_squared"],
                fit["slope_relative_se"],
                fit["control_pass"],
                fit["c0_nonnegative"],
                result.get("grid_monotonic"),
            )
        )
        lines.append(
            "PER_CALL_PER_TOKEN_SPLIT: {}.".format(
                result.get("per_call_per_token_split")
            )
        )
    else:
        lines.append(
            "FIT_GRID: status=TABLE_ONLY; reason={}.".format(
                result.get("fit_rejection", "not admissible")
            )
        )
    lines.append(
        "READ: status={}; reads={}; action={}.".format(
            result.get("status"), result.get("reads"), result.get("action")
        )
    )
    if result.get("error"):
        lines.append("INSTRUMENT ERROR: {}.".format(result["error"]))
    lines.append(
        "No anchor percentage, PR, merge, or graded-gain claim is made by this terminal."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def reference_medians(path):
    if not path or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    result = {}
    for t in (122, 244, 978):
        walls = [
            rec["wall_ms"]
            for entry in data.get("rounds", [])
            for rec in entry.get("arms", [])
            if rec.get("T") == t and "error" not in rec
        ]
        if len(walls) != 3:
            return None
        result[t] = statistics.median(walls)
    return result


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r30b_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    result = {"status": "INSTRUMENT_VOID", "arms": []}
    path = out / "probe.json"
    if not path.exists():
        result["error"] = "missing probe.json"
        write_outputs(out, result, prov, session)
        return
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        result["error"] = f"probe JSON error: {exc}"
        write_outputs(out, result, prov, session)
        return
    rounds = data.get("rounds", [])
    records = [rec for entry in rounds for rec in entry.get("arms", [])]
    valid = (
        data.get("complete") is True
        and not data.get("session_stopped")
        and data.get("wheel_so_md5") == EXPECTED_SO_MD5
        and data.get("pin_env") == "default"
        and data.get("full_prompt_sha256") == EXPECTED_FULL_PROMPT_SHA
        and len(data.get("warmup", [])) == 3
        and all(rec.get("discarded") is True for rec in data.get("warmup", []))
        and len(rounds) == 3
        and all(len(entry.get("arms", [])) == 18 for entry in rounds)
        and len(records) == 54
        and not any("error" in rec for rec in records)
        and data.get("output_gate", {}).get("match") is True
    )
    if not valid:
        result["error"] = (
            "warm process completeness, prompt, wheel, pin, rotation, output-gate, or error gate failed"
        )
        write_outputs(out, result, prov, session)
        return
    prompt_by_name = {row["name"]: row for row in data.get("arm_prompts", [])}
    arms = []
    state_diverged = False
    position_per_arm = {}
    for name in ARM_NAMES:
        rows = [rec for rec in records if rec.get("arm") == name]
        if len(rows) != 6 or name not in prompt_by_name:
            result["error"] = f"arm {name} does not have six measured reps"
            write_outputs(out, result, prov, session)
            return
        if any(
            rec.get("prompt_sha256") != prompt_by_name[name].get("prompt_sha256")
            for rec in rows
        ):
            result["error"] = f"arm {name} prompt SHA mismatch"
            write_outputs(out, result, prov, session)
            return
        walls = [rec["wall_ms"] for rec in rows]
        active = [rec.get("active_before_bytes", 0) for rec in rows]
        relative = relative_range(active)
        diverged = relative is not None and relative > STATE_REL_TOLERANCE
        state_diverged = state_diverged or diverged
        round_means = []
        for round_index in (1, 2, 3):
            round_walls = [
                rec["wall_ms"] for rec in rows if rec.get("round") == round_index
            ]
            if len(round_walls) != 2:
                result["error"] = "arm %s round %d is incomplete" % (
                    name,
                    round_index,
                )
                write_outputs(out, result, prov, session)
                return
            round_means.append(statistics.mean(round_walls))
        position_per_arm[name] = round_means[-1] - round_means[0]
        arms.append(
            {
                "name": name,
                "N": prompt_by_name[name]["N"],
                "form": prompt_by_name[name]["form"],
                "prompt_sha256": prompt_by_name[name]["prompt_sha256"],
                "n": len(walls),
                "median_ms": statistics.median(walls),
                "spread_ms": max(walls) - min(walls),
                "walls_ms": walls,
                "evictions": [rec.get("evictions", 0) for rec in rows],
                "active_before_relative_range": relative,
                "state_diverged": diverged,
            }
        )
    result["arms"] = arms
    result["state_diverged"] = state_diverged
    result["position_per_arm_ms"] = position_per_arm
    result["position_term_P_ms"] = statistics.mean(position_per_arm.values())
    by_name = {arm["name"]: arm for arm in arms}
    slow_489 = all(
        by_name[name]["median_ms"] >= SLOW_MS
        for name in ("489-cut", "489-reversed", "489-shuffled")
    )
    fast_neighbors = all(
        by_name[name]["median_ms"] < SLOW_MS for name in ("488", "490")
    )
    split_489 = by_name["489-cut"]["median_ms"] >= SLOW_MS and any(
        by_name[name]["median_ms"] < SLOW_MS
        for name in ("489-reversed", "489-shuffled")
    )
    pattern_reads = []
    if slow_489 and fast_neighbors:
        pattern_reads.append("ROW_COUNT_BUCKETING")
    if split_489:
        pattern_reads.append("CONTENT_BOUND_489")
    reference = reference_medians(os.environ.get("R30B_REFERENCE"))
    grid = None
    fit = None
    fit_rejection = "reference grid missing"
    if reference is not None:
        grid_values = {
            122: reference[122],
            244: reference[244],
            366: by_name["366"]["median_ms"],
            489: by_name["489-cut"]["median_ms"],
            610: by_name["610"]["median_ms"],
            732: by_name["732"]["median_ms"],
            977: by_name["977"]["median_ms"],
            978: reference[978],
        }
        grid = [{"T": t, "median_ms": grid_values[t]} for t in GRID_T]
        result["grid"] = grid
        result["grid_monotonic"] = all(
            grid_values[a] < grid_values[b] for a, b in itertools.pairwise(GRID_T)
        )
        fit_records = []
        for entry in rounds:
            for rec in entry["arms"]:
                if rec.get("arm") in ("366", "489-cut", "610", "732", "977"):
                    fit_records.append(
                        {
                            "T": rec["N"] if rec["arm"] != "489-cut" else 489,
                            "wall_ms": rec["wall_ms"],
                        }
                    )
        reference_data = json.loads(Path(os.environ["R30B_REFERENCE"]).read_text())
        for entry in reference_data.get("rounds", []):
            for rec in entry.get("arms", []):
                if rec.get("T") in (122, 244, 978):
                    fit_records.append({"T": rec["T"], "wall_ms": rec["wall_ms"]})
        try:
            candidate = fit_walls(fit_records)
            candidate["c0_nonnegative"] = candidate["c0_ms"] >= 0
            if (
                result["grid_monotonic"]
                and candidate["c0_nonnegative"]
                and candidate["control_pass"]
            ):
                fit = candidate
                result["fit"] = fit
                result["per_call_per_token_split"] = [
                    {
                        "T": row["T"],
                        "per_call_ms": row["median_ms"],
                        "per_token_ms": row["median_ms"] / row["T"],
                    }
                    for row in grid
                ]
            else:
                fit_rejection = (
                    "grid monotonicity, c0>=0, or SE(slope)/slope<=5% failed"
                )
        except (ValueError, ZeroDivisionError) as exc:
            fit_rejection = f"fit error: {exc}"
    else:
        result["grid_monotonic"] = False
    result["fit_rejection"] = fit_rejection
    reads = list(pattern_reads)
    action = []
    if not result["grid_monotonic"]:
        result["status"] = "INSTRUMENT_FINDING_FINAL"
        reads.append("GRID_NON_MONOTONIC")
        action.append("sampled in-model timer build; no third attempt")
    elif slow_489 and fast_neighbors:
        result["status"] = "ROW_COUNT_BUCKETING"
        action.append(
            "algorithm-selection path; measured transition at N=489 with no fixed 128/512/1024 bucket in the cited code"
        )
    elif split_489:
        result["status"] = "CONTENT_BOUND"
        action.append("per-layer matrix work")
    elif fit is not None:
        result["status"] = "FIT_GRID"
        reads.append("GRID_ADMISSIBLE")
        action.append("publish fit plus per-call/per-token split")
    else:
        result["status"] = "INSTRUMENT_FINDING_FINAL"
        reads.append("FIT_INADMISSIBLE")
        action.append("sampled in-model timer build; no third attempt")
    if state_diverged:
        reads.append("ARM_STATE_BYTE_DIVERGENCE")
    result["reads"] = reads
    result["action"] = "; ".join(action)
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
