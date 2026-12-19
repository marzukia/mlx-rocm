#!/usr/bin/env python3
"""Round 25 offline layer-scaling fit and terminal generation."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ACCEPTED_MS = 154.119
FLOOR_MS = 20.26
EIGHTY_LINE_GAP_MS = 26.9


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("tool_md5", "R25_TOOL"),
        ("analyze_md5", "R25_ANALYZE"),
        ("flagfile_md5", "R25_FLAGFILE"),
        ("wheel_so_md5", "R25_SO"),
        ("prompt_md5", "R25_PROMPT"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R25-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R25-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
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
    (out / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 25 terminal",
        "",
        "Provenance: tool_md5=%s; analyze_md5=%s; flagfile_md5=%s; wheel_so_md5=%s; prompt_md5=%s. Configuration overrides=none."
        % (
            prov.get("tool_md5", "missing"),
            prov.get("analyze_md5", "missing"),
            prov.get("flagfile_md5", "missing"),
            prov.get("wheel_so_md5", "missing"),
            prov.get("prompt_md5", "missing"),
        ),
        "Machine time: start=%s; done=%s; seconds=%s."
        % (timing["start"], timing["done"], timing["seconds"]),
    ]
    for L in (32, 16, 8, 1):
        arm = result.get("arms", {}).get(str(L))
        if not arm:
            lines.append("ARM L=%d status=MISSING." % L)
            continue
        lines.append(
            "ARM L=%d median_ms=%.3f spread_ms=%.3f readback_layers=%d loaded_config_layers=%d parameter_count=%d evictions=%s stream_stable=%s gate_match=%s valid=%s."
            % (
                L,
                arm["median_ms"],
                arm["spread_ms"],
                arm["readback_layer_count"],
                arm["loaded_config_layer_count"],
                arm["parameter_count"],
                arm["evictions"],
                arm["stream_stable"],
                arm["gate_match"],
                arm["valid"],
            )
        )
        lines.append("ARM_REPS L=%d walls_ms=%s." % (L, arm["walls_ms"]))
    if "l32_reproduction" in result:
        lines.append(
            "L32_REPRODUCTION: accepted_ms=%.3f floor_ms=%.2f reproduction=%s."
            % (ACCEPTED_MS, FLOOR_MS, result["l32_reproduction"])
        )
    if result.get("status") == "FIT":
        fit = result["fit"]
        lines.append(
            "FIT: status=FIT; a_ms=%.6f; b_ms_per_layer=%.6f; monotonic=True; read=%s; depth_32_work_ms=%.6f; eighty_line_gap_ms=%.1f."
            % (
                fit["intercept_ms"],
                fit["slope_ms_per_layer"],
                fit["read"],
                fit["depth_32_work_ms"],
                EIGHTY_LINE_GAP_MS,
            )
        )
    else:
        lines.append(
            "FIT: status=%s; no fit published. error=%s."
            % (result.get("status", "UNKNOWN"), result.get("error", "none"))
        )
    lines.append(
        "No percentage against the anchor is reported. No PR, no battery, no mistral re-run, and no answer-key rows."
    )
    (out / "terminal.md").write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r25_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    result = {"status": "INSTRUMENT_FINDING", "arms": {}}
    for L in (32, 16, 8, 1):
        path = out / ("L%d.json" % L)
        if not path.exists():
            result["error"] = "missing L%d result" % L
            write_outputs(out, result, prov, session)
            return
        data = json.loads(path.read_text())
        walls = data["walls_ms"]
        valid = (
            len(walls) == 5
            and data["readback_layer_count"] == L
            and data["loaded_config_layer_count"] == L
            and data["parameter_count"] > 0
            and not data["churned"]
            and data["stream_stable"]
            and (L != 32 or data["gate_match"] is True)
        )
        result["arms"][str(L)] = {
            "median_ms": data["median_ms"],
            "spread_ms": data["spread_ms"],
            "walls_ms": walls,
            "readback_layer_count": data["readback_layer_count"],
            "loaded_config_layer_count": data["loaded_config_layer_count"],
            "parameter_count": data["parameter_count"],
            "evictions": data["evictions"],
            "churned": data["churned"],
            "stream_stable": data["stream_stable"],
            "gate_match": data["gate_match"],
            "valid": valid,
        }
    l32 = result["arms"]["32"]
    reproduction = abs(l32["median_ms"] - ACCEPTED_MS) <= FLOOR_MS
    result["l32_reproduction"] = reproduction
    if not all(arm["valid"] for arm in result["arms"].values()):
        result["error"] = (
            "one or more arms failed the structure, stream, cache, or pin gate"
        )
        write_outputs(out, result, prov, session)
        return
    if not reproduction:
        result["status"] = "DIFFERENT_STATE"
        result["error"] = "L32 median is outside the pre-registered reproduction floor"
        write_outputs(out, result, prov, session)
        return
    ordered = [result["arms"][str(L)] for L in (1, 8, 16, 32)]
    xs = [1.0, 8.0, 16.0, 32.0]
    ys = [arm["median_ms"] for arm in ordered]
    monotonic = all(a < b for a, b in zip(ys, ys[1:]))
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    if not monotonic or slope <= 0:
        result["error"] = "non-monotonic wall or non-positive slope"
        write_outputs(out, result, prov, session)
        return
    result["status"] = "FIT"
    result["fit"] = {
        "intercept_ms": intercept,
        "slope_ms_per_layer": slope,
        "monotonic": monotonic,
        "read": "FIXED_COST_TARGET" if intercept >= 20 else "PER_LAYER_TARGET",
        "depth_32_work_ms": slope * 32,
        "eighty_line_gap_ms": EIGHTY_LINE_GAP_MS,
    }
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
