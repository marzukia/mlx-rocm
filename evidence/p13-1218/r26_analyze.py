#!/usr/bin/env python3
"""Round 26 offline replay analysis and terminal generation."""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

LAYER_COST_MS = 4.629642279370255
LAYER_COUNT = 32
DECIDE = re.compile(
    r"\[gemm-decide\] M=(?P<M>\d+) N=(?P<N>\d+) K=(?P<K>\d+) "
    r"dt=(?P<dt>\d+) batch=(?P<batch>\d+) path=(?P<path>\S+) algo=(?P<algo>\S+)"
)
START = re.compile(r"B-R26-REP-START rep=(\d+)")
END = re.compile(r"B-R26-REP-END rep=(\d+)")


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("extract_md5", "R26_EXTRACT"),
        ("replay_md5", "R26_REPLAY"),
        ("analyze_md5", "R26_ANALYZE"),
        ("wheel_so_md5", "R26_SO"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R26-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R26-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def expected_counter(shape):
    counter = Counter()
    for row in shape["classes"]:
        key = (
            row["M"],
            row["N"],
            row["K"],
            row["dt"],
            row["batch"],
            row["path"],
            row["algo"],
        )
        counter[key] = row["launches_per_rep"]
    return counter


def replay_counters(log_text):
    counters = {}
    current = None
    for line in log_text.splitlines():
        start = START.search(line)
        if start:
            current = int(start.group(1))
            counters.setdefault(current, Counter())
            continue
        if END.search(line):
            current = None
            continue
        match = DECIDE.search(line)
        if match and current is not None:
            key = (
                int(match.group("M")),
                int(match.group("N")),
                int(match.group("K")),
                int(match.group("dt")),
                int(match.group("batch")),
                match.group("path"),
                match.group("algo"),
            )
            counters[current][key] += 1
    return counters


def differing_fields(expected, actual):
    names = ("M-N-K", "dtype", "batch", "path", "algorithm id")
    fields = []
    for index, name in enumerate(names):
        if {key[index] for key in expected} != {key[index] for key in actual}:
            fields.append(name)
    if expected != actual and not fields:
        fields.append("launch multiset")
    return fields or ["replay decisions"]


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 26 terminal",
        "",
        "Provenance: extract_md5=%s; replay_md5=%s; analyze_md5=%s; wheel_so_md5=%s. Configuration overrides=none."
        % (
            prov.get("extract_md5", "missing"),
            prov.get("replay_md5", "missing"),
            prov.get("analyze_md5", "missing"),
            prov.get("wheel_so_md5", "missing"),
        ),
        "Machine time: start=%s; done=%s; seconds=%s."
        % (timing["start"], timing["done"], timing["seconds"]),
        "SHAPE DIGEST: %s. Layer count=%d; steady launches per rep=%d."
        % (
            result.get("shape_list_digest_sha256", "missing"),
            LAYER_COUNT,
            result.get("launches_per_rep", 0),
        ),
        "UNIT CROSSCHECK: ok=%s; full-list median ms=%.6f; per-layer median ms=%.6f; layer-cost basis ms/layer=%.6f."
        % (
            result.get("unit_crosscheck_ok", False),
            result.get("full_list_median_ms", 0),
            result.get("per_layer_median_ms", 0),
            LAYER_COST_MS,
        ),
        "REPLAY DECISIONS: match=%s; differing fields=%s."
        % (result.get("replay_match", False), result.get("differing_fields", [])),
        "STEADY REPS: n=%d; full-list walls ms=%s; per-layer walls ms=%s."
        % (
            result.get("steady_n", 0),
            result.get("full_list_walls_ms", []),
            result.get("per_layer_walls_ms", []),
        ),
        "READ: status=%s; ratio=%.6f; read=%s."
        % (
            result.get("status", "UNKNOWN"),
            result.get("ratio", 0),
            result.get("read", "NONE"),
        ),
    ]
    if result.get("error"):
        lines.append("INSTRUMENT ERROR: %s." % result["error"])
    lines.append(
        "PARAMETER COUNT NOTE: %s" % result.get("parameter_count_definition", "missing")
    )
    lines.append(
        "No speed sentence and no anchor percentage. No PR, no battery, no mistral re-run, and no answer-key rows."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r26_analyze.py RAW_OUT_DIR REPLAY_LOG")
    out, log_path = map(Path, sys.argv[1:])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    replay = json.loads((out / "replay.json").read_text())
    shape = replay["shape_list"]
    steady = replay["steady"]
    full_walls = steady["full_list_walls_ms"]
    layer_walls = steady["per_layer_walls_ms"]
    recomputed = [wall / LAYER_COUNT for wall in full_walls]
    unit_ok = all(abs(a - b) < 1e-6 for a, b in zip(recomputed, layer_walls))
    expected = expected_counter(shape)
    actual = replay_counters(log_path.read_text(errors="replace"))
    steady_reps = [r["rep"] for r in replay["reps"] if not r["cold"]]
    replay_match = all(actual.get(rep, Counter()) == expected for rep in steady_reps)
    fields = (
        sorted(
            {
                field
                for rep in steady_reps
                for field in differing_fields(expected, actual.get(rep, Counter()))
            }
        )
        if not replay_match
        else []
    )
    per_layer_median = steady["median_per_layer_ms"]
    ratio = per_layer_median / LAYER_COST_MS
    result = {
        "status": "INSTRUMENT_VOID",
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "launches_per_rep": shape["launches_per_rep"],
        "steady_n": steady["n"],
        "full_list_median_ms": steady["median_full_list_ms"],
        "full_list_walls_ms": full_walls,
        "per_layer_median_ms": per_layer_median,
        "per_layer_walls_ms": layer_walls,
        "unit_crosscheck_ok": unit_ok,
        "replay_match": replay_match,
        "differing_fields": fields,
        "ratio": ratio,
        "layer_cost_ms": LAYER_COST_MS,
        "parameter_count_definition": replay["parameter_count_definition"],
    }
    if not unit_ok:
        result["error"] = "per-layer unit crosscheck failed"
        result["differing_fields"] = ["units"]
    elif not replay_match:
        result["error"] = "replay decisions differ from the banked shape multiset"
    elif ratio > 1.0:
        result["status"] = "INSTRUMENT_VOID"
        result["read"] = "READ_C_EXCEEDS_LAYER_COST"
        result["error"] = "standalone sum exceeds the measured layer cost"
    elif ratio < 0.70:
        result["status"] = "READ_B"
        result["read"] = "LAYER_NOT_MATMUL_BOUND"
    elif 0.80 <= ratio <= 1.0:
        result["status"] = "READ_A"
        result["read"] = "MATMUL_KERNELS"
    else:
        result["status"] = "UNRESOLVED"
        result["read"] = "NO_PRE_REGISTERED_READ"
        result["error"] = "ratio is between the pre-registered read bands"
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
