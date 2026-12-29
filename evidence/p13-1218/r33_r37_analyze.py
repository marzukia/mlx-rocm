#!/usr/bin/env python3
"""Offline gates and terminals for the registered R33/R37 probes."""

import csv
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from r24_analyze import class_for

EXPECTED_SO = "7f741814096164ab1883328c11882965"
EXPECTED_FULL_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def machine_time(session):
    match = re.search(
        r"R33R37-START (\d{2}:\d{2}:\d{2}).*?R33R37-(?:PROBE-)?DONE (\d{2}:\d{2}:\d{2})",
        session,
        re.DOTALL,
    )
    if not match:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(match.group(2)) - seconds(match.group(1))
    if elapsed < 0:
        elapsed += 86400
    return {"start": match.group(1), "done": match.group(2), "seconds": elapsed}


def write_terminal(raw, mode, payload, result, session):
    lines = [
        "# ROUND %s terminal" % ("33" if mode == "r33" else "37"),
        "",
        "Provenance: wheel_so_md5={}; pin=default; full_prompt_sha256={}; mode={}; complete={}.".format(
            payload.get("wheel_so_md5"),
            payload.get("full_prompt_sha256"),
            mode,
            payload.get("complete"),
        ),
        f"MACHINE TIME: {json.dumps(machine_time(session), sort_keys=True)}.",
        "STATUS: {}.".format(result.get("status")),
    ]
    if result.get("errors"):
        lines.append("ERRORS: {}.".format("; ".join(result["errors"])))
    if mode == "r33":
        profiler = result.get("profiler", {})
        coverage = result.get("coverage", {})
        lines += [
            "PROFILER: path={}; md5={}; support_banner=session.log; csv_rows={}; selected_kernel_rows={}.".format(
                profiler.get("path"),
                profiler.get("md5"),
                profiler.get("csv_rows", 0),
                profiler.get("selected_kernel_rows", 0),
            ),
            "COVERAGE: ratio={}; band=0.85-1.0; ok={}; gpu_total_ms={}; profile_wall_total_ms={}.".format(
                coverage.get("ratio"),
                coverage.get("ok"),
                coverage.get("gpu_total_ms"),
                coverage.get("profile_wall_total_ms"),
            ),
        ]
    for arm in result.get("arms", []):
        lines.append(
            "ARM {} N={} state={} n={} median_ms={} hits={} inserts={} evictions={} decide_lines={} path_counts={} path_label={}.".format(
                arm.get("name"),
                arm.get("N"),
                arm.get("state"),
                arm.get("n"),
                arm.get("median_ms"),
                arm.get("hits"),
                arm.get("inserts"),
                arm.get("evictions"),
                arm.get("decide_lines"),
                json.dumps(arm.get("path_counts", {}), sort_keys=True),
                arm.get("path_label"),
            )
        )
        for rec in arm.get("records", []):
            lines.append(
                "REP arm={} round={} rep={} wall_ms={} hits={} inserts={} evictions={} decide_lines={} path_counts={} stream_sha={}.".format(
                    arm.get("name"),
                    rec.get("round"),
                    rec.get("rep"),
                    rec.get("wall_ms"),
                    rec.get("hits"),
                    rec.get("inserts"),
                    rec.get("evictions"),
                    rec.get("decide_lines"),
                    json.dumps(rec.get("path_counts", {}), sort_keys=True),
                    rec.get("stream_sha"),
                )
            )
    if result.get("read"):
        lines.append("READ: {}.".format(result["read"]))
    if result.get("comparisons"):
        for comparison in result["comparisons"]:
            lines.append(f"COMPARISON: {json.dumps(comparison, sort_keys=True)}.")
    lines.append(
        "No PR, no anchor change, no engine change; raw logs and JSON remain on <BOX>."
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")


def failure(raw, mode, payload, errors, session):
    result = {"status": "INSTRUMENT_VOID", "errors": errors, "arms": []}
    (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    write_terminal(raw, mode, payload, result, session)
    return 2


def profiler_result(raw, records):
    trace_roots = (raw.parent / "profile_trace", raw / "profile_trace")
    csv_paths = sorted(
        {
            p
            for root in trace_roots
            if root.exists()
            for p in root.rglob("*_kernel_trace.csv")
        }
    )
    if len(csv_paths) != 1:
        return {
            "status": "PROFILER_UNSUPPORTED",
            "error": "expected one kernel trace CSV, found %d" % len(csv_paths),  # noqa: UP031
            "profiler": {"csv_rows": 0, "selected_kernel_rows": 0},
            "coverage": {"ratio": None, "ok": False},
        }
    csv_path = csv_paths[0]
    rows_by_rep = {id(rec): [] for rec in records}
    csv_rows = 0
    with csv_path.open(errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            csv_rows += 1
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            start = int(row["Start_Timestamp"])
            for rec in records:
                if rec.get("start_ns", 0) <= start <= rec.get("end_ns", 0):
                    rows_by_rep[id(rec)].append((row, start))
                    break
    kernels = defaultdict(lambda: {"launches": 0, "gpu_ns": 0})
    classes = defaultdict(lambda: {"launches": 0, "gpu_ns": 0})
    selected = 0
    total_gpu_ns = 0
    rep_rows = []
    for rec in records:
        rep_gpu_ns = 0
        rep_launches = 0
        for row, start in rows_by_rep[id(rec)]:
            name = row.get("Kernel_Name") or "(unnamed)"
            duration = max(0, int(row["End_Timestamp"]) - start)
            kernels[name]["launches"] += 1
            kernels[name]["gpu_ns"] += duration
            cls = class_for(name)
            classes[cls]["launches"] += 1
            classes[cls]["gpu_ns"] += duration
            rep_gpu_ns += duration
            rep_launches += 1
            selected += 1
            total_gpu_ns += duration
        rep_rows.append(
            {
                "rep": rec.get("rep"),
                "wall_ms": rec.get("wall_ms"),
                "gpu_ms": rep_gpu_ns / 1e6,
                "launches": rep_launches,
            }
        )
    wall_total_ms = sum(rec["wall_ms"] for rec in records)
    gpu_total_ms = total_gpu_ns / 1e6
    ratio = gpu_total_ms / wall_total_ms if wall_total_ms else None
    coverage_ok = ratio is not None and 0.85 <= ratio <= 1.0
    class_rows = {
        name: {
            "gpu_ms": row["gpu_ns"] / 1e6,
            "launches": row["launches"],
            "share_ratio": (
                row["gpu_ns"] / 1e6 / wall_total_ms if wall_total_ms else None
            ),
        }
        for name, row in classes.items()
    }
    kernel_rows = [
        {"kernel": name, "launches": row["launches"], "gpu_ms": row["gpu_ns"] / 1e6}
        for name, row in sorted(
            kernels.items(), key=lambda item: (-item[1]["gpu_ns"], item[0])
        )
    ]
    return {
        "status": "PARTITION" if coverage_ok else "INSTRUMENT_FINDING",
        "profiler": {
            "path": str(csv_path),
            "csv": str(csv_path),
            "csv_rows": csv_rows,
            "selected_kernel_rows": selected,
        },
        "coverage": {
            "ratio": ratio,
            "ok": coverage_ok,
            "gpu_total_ms": gpu_total_ms,
            "profile_wall_total_ms": wall_total_ms,
            "rep_rows": rep_rows,
        },
        "classes": class_rows if coverage_ok else {},
        "kernels": kernel_rows if coverage_ok else [],
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: r33_r37_analyze.py RAW_DIR [PROFILER]")
    raw = Path(sys.argv[1])
    profiler_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    session_path = raw / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    try:
        payload = json.loads((raw / "probe.json").read_text())
    except Exception as exc:  # noqa: BLE001
        return failure(raw, "r33", {}, [f"probe.json unreadable: {exc}"], session)
    mode = payload.get("mode")
    if mode not in {"r33", "r37"}:
        return failure(raw, "r33", payload, ["mode missing or invalid"], session)
    problems = []
    if not payload.get("complete"):
        problems.append("probe incomplete")
    if payload.get("session_stopped"):
        problems.append("session stopped before completion")
    if payload.get("pin_env") != "default":
        problems.append("pin is not default")
    if payload.get("wheel_so_md5") != EXPECTED_SO:
        problems.append("wheel mismatch")
    if payload.get("full_prompt_sha256") != EXPECTED_FULL_SHA:
        problems.append("full prompt SHA mismatch")
    expected_arms = (
        [str(n) for n in (978, 610, 420, 366)]
        if mode == "r33"
        else [
            "%d-%s" % (n, state)  # noqa: UP031
            for n in (420, 489, 610, 978)
            for state in ("off", "on")
        ]
    )
    prompts = payload.get("arm_prompts", [])
    if [p.get("arm") for p in prompts] != expected_arms:
        problems.append("arm list mismatch")
    expected_sha = {p["arm"]: p["prompt_sha256"] for p in prompts}
    rounds = payload.get("rounds", [])
    expected_rounds = 3 if mode == "r33" else 4
    expected_per_round = len(expected_arms) * (2 if mode == "r33" else 1)
    if len(rounds) != expected_rounds:
        problems.append("expected %d rounds" % expected_rounds)  # noqa: UP031
    records_by_arm = {name: [] for name in expected_arms}
    for round_index, entry in enumerate(rounds, 1):
        records = entry.get("arms", [])
        if len(records) != expected_per_round:
            problems.append("round %d has %d records" % (round_index, len(records)))  # noqa: UP031
        for rec in records:
            name = rec.get("arm")
            if name not in records_by_arm:
                problems.append(f"unexpected arm {name}")
                continue
            if rec.get("error"):
                problems.append("arm %s round %d has an error" % (name, round_index))  # noqa: UP031
            if rec.get("prompt_sha256") != expected_sha.get(name):
                problems.append(f"prompt SHA mismatch at arm {name}")
            for field in (
                "wall_ms",
                "hits",
                "inserts",
                "evictions",
                "decide_lines",
                "path_counts",
                "start_ns",
                "end_ns",
            ):
                if field not in rec:
                    problems.append(f"missing {field} at arm {name}")
            if mode == "r37":
                expected_knob = "unset" if rec.get("state") == "off" else "2048"
                if rec.get("knob_value") != expected_knob:
                    problems.append(f"knob value mismatch at arm {name}")
            records_by_arm[name].append(rec)
    warmup = payload.get("warmup", [])
    if len(warmup) != 3 or any("error" in rec for rec in warmup):
        problems.append("warmup incomplete or errored")
    output_gates = payload.get("output_gates", {})
    if mode == "r33" and not output_gates.get("pin", {}).get("match"):
        problems.append("output pin mismatch")
    if mode == "r37":
        for name in expected_arms:
            if "error" in output_gates.get(name, {}) or not output_gates.get(
                name, {}
            ).get("logits_sha256"):
                problems.append(f"output gate missing at arm {name}")
    if problems:
        return failure(raw, mode, payload, problems, session)
    arms = []
    all_records = []
    for name in expected_arms:
        records = records_by_arm[name]
        all_records.extend(records)
        walls = [r["wall_ms"] for r in records]
        hits = [r["hits"] for r in records]
        inserts = [r["inserts"] for r in records]
        evictions = [r["evictions"] for r in records]
        path_counts = defaultdict(int)
        for rec in records:
            for path, count in rec["path_counts"].items():
                path_counts[path] += count
        path_label = (
            "PATH_COLD"
            if hits and all(h == 0 for h in hits)
            else ("PATH_MIXED" if any(h == 0 for h in hits) else "PATH_WARM")
        )
        arm = {
            "name": name,
            "N": records[0]["N"],
            "state": records[0]["state"],
            "n": len(records),
            "median_ms": statistics.median(walls),
            "spread_ms": max(walls) - min(walls),
            "walls_ms": walls,
            "hits": hits,
            "inserts": inserts,
            "evictions": evictions,
            "decide_lines": [r["decide_lines"] for r in records],
            "path_counts": dict(path_counts),
            "path_label": path_label,
            "records": records,
        }
        arms.append(arm)
        (raw / (f"arm_{name}.json")).write_text(json.dumps(arm, indent=2) + "\n")
    result = {
        "status": "PARTITION" if mode == "r37" else "INSTRUMENT_FINDING",
        "arms": arms,
    }
    if mode == "r33":
        profile = profiler_result(raw, all_records)
        result.update(profile)
        result["profiler"]["path"] = str(profiler_path) if profiler_path else "missing"
        result["profiler"]["md5"] = (
            md5(profiler_path)
            if profiler_path and profiler_path.exists()
            else "missing"
        )
        if result["status"] == "PARTITION" and not output_gates["pin"]["match"]:
            result["status"] = "DIFFERENT_STATE"
    else:
        by_name = {arm["name"]: arm for arm in arms}
        comparisons = []
        path_warmed = False
        outputs_differ = False
        wall_changed = False
        for n in (420, 489, 610, 978):
            off = by_name["%d-off" % n]  # noqa: UP031
            on = by_name["%d-on" % n]  # noqa: UP031
            off_gate = output_gates["%d-off" % n]  # noqa: UP031
            on_gate = output_gates["%d-on" % n]  # noqa: UP031
            token_match = off_gate.get("generated_token_ids") == on_gate.get(
                "generated_token_ids"
            )
            logits_match = off_gate.get("logits_sha256") == on_gate.get("logits_sha256")
            warmed = any(h == 0 for h in off["hits"]) and any(h > 0 for h in on["hits"])
            changed = off["median_ms"] != on["median_ms"]
            path_warmed = path_warmed or warmed
            outputs_differ = outputs_differ or not (token_match and logits_match)
            wall_changed = wall_changed or changed
            comparisons.append(
                {
                    "N": n,
                    "token_stream_match": token_match,
                    "logits_checksum_match": logits_match,
                    "path_warmed": warmed,
                    "wall_changed": changed,
                    "off_median_ms": off["median_ms"],
                    "on_median_ms": on["median_ms"],
                }
            )
        if path_warmed and not outputs_differ:
            read = "PATH_CHOICE_CAUSAL_FIX_CANDIDATE"
        elif wall_changed and outputs_differ:
            read = "DIAGNOSTIC_ONLY_C13_BOUGHT_BY_SUBSTITUTION"
        elif not path_warmed and not wall_changed and not outputs_differ:
            read = "KNOB_INERT_ON_THIS_PATH"
        else:
            read = "UNNAMED"
        result["read"] = read
        result["comparisons"] = comparisons
    result["provenance"] = {
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "full_prompt_sha256": payload.get("full_prompt_sha256"),
        "probe_md5": md5(raw / "probe.json"),
        "profiler_md5": result.get("profiler", {}).get("md5", "not-used"),
    }
    (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    write_terminal(raw, mode, payload, result, session)
    if mode == "r33" and result.get("coverage", {}).get("ok") is not True:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
