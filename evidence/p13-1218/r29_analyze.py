#!/usr/bin/env python3
"""Round 29 offline prompt-length scaling fit and fixed reads."""

import hashlib
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
REFERENCE_MS = 155.2205
SCATTER_MS = 5.45
MAX_RELATIVE_SLOPE_SE = 0.05
TS = (978, 489, 244, 122)


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("probe_md5", "R29_PROBE"),
        ("analyze_md5", "R29_ANALYZE"),
        ("wheel_so_md5", "R29_SO"),
        ("prompt_md5", "R29_PROMPT"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R29-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R29-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def solve(matrix, vector):
    a = [list(row) + [value] for row, value in zip(matrix, vector)]
    n = len(a)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("singular fit matrix")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [value / scale for value in a[col]]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            a[row] = [x - factor * y for x, y in zip(a[row], a[col])]
    return [row[-1] for row in a]


def invert(matrix):
    n = len(matrix)
    columns = []
    for col in range(n):
        unit = [1.0 if row == col else 0.0 for row in range(n)]
        columns.append(solve(matrix, unit))
    return [[columns[col][row] for col in range(n)] for row in range(n)]


def normal_matrix(rows):
    return [[sum(row[i] * row[j] for row in rows) for j in range(3)] for i in range(3)]


def quadratic_fit(arms):
    ordered = sorted(arms, key=lambda arm: arm["T"])
    xs = [float(arm["T"]) for arm in ordered]
    ys = [arm["steady_median_ms"] for arm in ordered]
    median_rows = [[1.0, x, x * x] for x in xs]
    normal = normal_matrix(median_rows)
    rhs = [sum(row[i] * y for row, y in zip(median_rows, ys)) for i in range(3)]
    coefficients = solve(normal, rhs)
    raw_rows = []
    raw_walls = []
    for arm in ordered:
        for wall in arm["steady_walls_ms"]:
            x = float(arm["T"])
            raw_rows.append([1.0, x, x * x])
            raw_walls.append(wall)
    residuals = [
        y - sum(c * x for c, x in zip(coefficients, row))
        for row, y in zip(raw_rows, raw_walls)
    ]
    dof = len(raw_rows) - 3
    if dof <= 0:
        raise ValueError("insufficient raw walls for uncertainty")
    sigma2 = sum(value * value for value in residuals) / dof
    inverse = invert(normal_matrix(raw_rows))
    covariance = [[sigma2 * value for value in row] for row in inverse]
    slope_se = math.sqrt(max(covariance[1][1], 0.0))
    slope = coefficients[1]
    relative_se = slope_se / abs(slope) if slope else None
    wall_978 = coefficients[0] + coefficients[1] * 978 + coefficients[2] * 978 * 978
    linear_share = coefficients[1] * 978 / wall_978 if wall_978 else None
    quadratic_share = coefficients[2] * 978 * 978 / wall_978 if wall_978 else None
    return {
        "c0_ms": coefficients[0],
        "c1_ms_per_token": coefficients[1],
        "c2_ms_per_token_squared": coefficients[2],
        "slope_se": slope_se,
        "slope_relative_se": relative_se,
        "relative_se_control_pass": relative_se is not None
        and relative_se <= MAX_RELATIVE_SLOPE_SE,
        "uncertainty_method": "quadratic OLS on four steady arm medians; raw steady-wall residuals around that curve; dof=13",
        "monotonic": all(a < b for a, b in itertools.pairwise(ys)),
        "wall_at_978_ms": wall_978,
        "linear_share_at_978": linear_share,
        "quadratic_share_at_978": quadratic_share,
        "raw_wall_count": len(raw_walls),
    }


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 29 terminal",
        "",
        "Provenance: probe_md5={}; analyze_md5={}; wheel_so_md5={}; prompt_md5={}. Configuration: full 32-layer depth, default pin, no cache-size override.".format(
            *tuple(
                prov.get(key, "missing")
                for key in ("probe_md5", "analyze_md5", "wheel_so_md5", "prompt_md5")
            )
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
    ]
    for arm in result.get("arms", []):
        lines.append(
            "ARM T=%d status=%s prompt_tokens=%d prompt_sha256=%s steady_n=%s median_ms=%s spread_ms=%s evictions=%s stream_stable=%s live_bytes_max=%s wheel_so_md5=%s."  # noqa: UP031
            % (
                arm.get("T"),
                arm.get("status"),
                arm.get("prompt_tokens"),
                arm.get("prompt_sha256", "missing"),
                arm.get("steady_n"),
                arm.get("steady_median_ms"),
                arm.get("spread_ms"),
                arm.get("evictions"),
                arm.get("stream_stable"),
                arm.get("live_bytes_max"),
                arm.get("wheel_so_md5", "missing"),
            )
        )
        lines.append(
            "ARM_WALLS T=%d steady_walls_ms=%s."  # noqa: UP031
            % (arm.get("T"), arm.get("steady_walls_ms"))
        )
    gate = result.get("t978_gate")
    if gate:
        lines.append(
            "T978_REPRODUCTION: reference_ms={:.4f} scatter_ms={:.2f} measured_ms={} delta_ms={} pass={}.".format(
                REFERENCE_MS,
                SCATTER_MS,
                gate.get("measured_ms"),
                gate.get("delta_ms"),
                gate.get("pass"),
            )
        )
    fit = result.get("fit")
    if fit:
        lines.append(
            "FIT: status={}; c0_ms={:.6f}; c1_ms_per_token={:.9f}; c2_ms_per_token_squared={:.12f}; slope_se={:.9f}; relative_se={}; control_pass={}; monotonic={}; wall_at_978_ms={:.6f}; linear_share_at_978={}; quadratic_share_at_978={}; uncertainty_method={}.".format(
                fit.get("status"),
                fit["c0_ms"],
                fit["c1_ms_per_token"],
                fit["c2_ms_per_token_squared"],
                fit["slope_se"],
                fit.get("slope_relative_se"),
                fit.get("relative_se_control_pass"),
                fit.get("monotonic"),
                fit["wall_at_978_ms"],
                fit.get("linear_share_at_978"),
                fit.get("quadratic_share_at_978"),
                fit.get("uncertainty_method"),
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r29_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    result = {"status": "INSTRUMENT_VOID", "arms": []}
    arms = []
    for t in TS:
        path = out / ("T%d.json" % t)  # noqa: UP031
        if not path.exists():
            result["error"] = "missing T%d result" % t  # noqa: UP031
            write_outputs(out, result, prov, session)
            return
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            result["error"] = "T%d JSON error: %s" % (t, exc)  # noqa: UP031
            write_outputs(out, result, prov, session)
            return
        steady = data.get("steady", {})
        walls = steady.get("walls_ms", [])
        successful = [r for r in data.get("reps", []) if "error" not in r]
        live_values = [
            r.get("active_after_bytes")
            for r in successful
            if r.get("active_after_bytes") is not None
        ]
        valid = (
            data.get("T") == t
            and data.get("prompt_tokens") == t
            and bool(data.get("prompt_sha256"))
            and data.get("wheel_so_md5") == EXPECTED_SO_MD5
            and data.get("pin_env") == "default"
            and data.get("readback_layer_count") == 32
            and data.get("loaded_config_layer_count") == 32
            and len(data.get("reps", [])) == 5
            and steady.get("n") == 4
            and len(walls) == 4
            and not data.get("churned")
            and not any(evictions for evictions in data.get("evictions", []))
            and data.get("stream_stable") is True
            and data.get("counter_layout_valid") is True
            and not any("error" in r for r in data.get("reps", []))
            and (t != 978 or data.get("output_gate", {}).get("match") is True)
        )
        arm = {
            "T": t,
            "status": (
                "OK"
                if valid
                else ("DIFFERENT_STATE" if data.get("churned") else "VOID")
            ),
            "prompt_tokens": data.get("prompt_tokens"),
            "prompt_sha256": data.get("prompt_sha256"),
            "wheel_so_md5": data.get("wheel_so_md5"),
            "pin_env": data.get("pin_env"),
            "steady_n": steady.get("n"),
            "steady_median_ms": steady.get("median_ms"),
            "spread_ms": steady.get("spread_ms"),
            "steady_walls_ms": walls,
            "evictions": data.get("evictions"),
            "stream_stable": data.get("stream_stable"),
            "live_bytes_max": max(live_values) if live_values else None,
            "valid": valid,
        }
        arms.append(arm)
    result["arms"] = arms
    t978 = next(arm for arm in arms if arm["T"] == 978)
    if t978["steady_median_ms"] is not None:
        delta = t978["steady_median_ms"] - REFERENCE_MS
        gate = {
            "reference_ms": REFERENCE_MS,
            "scatter_ms": SCATTER_MS,
            "measured_ms": t978["steady_median_ms"],
            "delta_ms": delta,
            "pass": abs(delta) <= SCATTER_MS,
        }
        result["t978_gate"] = gate
    else:
        result["t978_gate"] = {"pass": False, "error": "missing steady median"}
    if not all(arm["valid"] for arm in arms):
        result["error"] = (
            "one or more arms failed prompt, depth, wheel, pin, stream, counter, eviction, completeness, or output gates"
        )
        write_outputs(out, result, prov, session)
        return
    if not result["t978_gate"]["pass"]:
        result["status"] = "DIFFERENT_STATE"
        result["error"] = "T=978 arm is outside the accepted cross-process scatter gate"
        write_outputs(out, result, prov, session)
        return
    try:
        fit = quadratic_fit(arms)
    except (ValueError, ZeroDivisionError) as exc:
        result["error"] = f"fit error: {exc}"
        write_outputs(out, result, prov, session)
        return
    reads = []
    action = []
    if not fit["monotonic"]:
        fit["status"] = "INSTRUMENT_FINDING"
        reads.append("NON_MONOTONIC")
        action.append("sampled in-model timer next")
    elif fit["slope_relative_se"] is None or not fit["relative_se_control_pass"]:
        fit["status"] = "INSTRUMENT_FINDING"
        reads.append("SLOPE_SE_CONTROL_FAILED")
        action.append("sampled in-model timer next")
    else:
        fit["status"] = "FIT"
        if fit["c0_ms"] >= 20:
            reads.append("FIXED_COST_TARGET")
            action.append(
                "price token-independent cost against the 28.0 ms milestone gap"
            )
        elif (
            fit["linear_share_at_978"] is not None
            and fit["linear_share_at_978"] >= 0.70
        ):
            reads.append("PER_TOKEN_IN_MODEL_TIMER_NEXT")
            action.append(
                "build sampled in-model timer with device sync every 16th call, disclosed amortised cost, and bounded coverage"
            )
        else:
            reads.append("NO_PREREGISTERED_BRANCH")
            action.append("Cloudy order required")
        if (
            fit["quadratic_share_at_978"] is not None
            and fit["quadratic_share_at_978"] >= 0.10
        ):
            reads.append("ATTENTION_QUADRATIC_CANDIDATE")
            action.append("attention quadratic work gets its own candidate")
    result["fit"] = fit
    result["reads"] = reads
    result["action"] = "; ".join(action)
    result["status"] = fit["status"]
    if fit["status"] != "FIT":
        result["error"] = "fit failed monotonicity or slope-uncertainty control"
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
