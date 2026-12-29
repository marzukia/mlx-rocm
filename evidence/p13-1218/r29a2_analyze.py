#!/usr/bin/env python3
"""Round 29a2 offline warm-state scaling analysis."""

import hashlib
import itertools
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

from r29_analyze import invert, normal_matrix, solve

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
EXPECTED_FULL_PROMPT_SHA = (
    "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
)
REFERENCE_MS = 155.2205
SCATTER_MS = 5.45
MAX_RELATIVE_SLOPE_SE = 0.05
STATE_REL_TOLERANCE = 0.05
TS = (122, 244, 489, 978)
ROUNDS = (
    (1, (978, 244, 489, 122)),
    (2, (244, 122, 978, 489)),
    (3, (489, 978, 122, 244)),
)


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    result = {}
    for label, var in (
        ("probe_md5", "R29A2_PROBE"),
        ("analyze_md5", "R29A2_ANALYZE"),
        ("fit_lib_md5", "R29A2_FIT_LIB"),
        ("wheel_so_md5", "R29A2_SO"),
        ("prompt_md5", "R29A2_PROMPT"),
    ):
        path = os.environ.get(var)
        result[label] = md5_file(path) if path and Path(path).exists() else "missing"
    return result


def machine_time(session):
    start = re.search(r"R29A2-START (\d{2}:\d{2}:\d{2})", session)
    done = re.search(r"R29A2-ARMS-DONE (\d{2}:\d{2}:\d{2})", session)
    if not start or not done:
        return {"start": "missing", "done": "missing", "seconds": None}

    def seconds(value):
        h, m, s = (int(x) for x in value.split(":"))
        return h * 3600 + m * 60 + s

    elapsed = seconds(done.group(1)) - seconds(start.group(1))
    if elapsed < 0:
        elapsed += 24 * 3600
    return {"start": start.group(1), "done": done.group(1), "seconds": elapsed}


def fit_walls(records):
    rows = [[1.0, float(r["T"]), float(r["T"]) ** 2] for r in records]
    ys = [r["wall_ms"] for r in records]
    normal = normal_matrix(rows)
    rhs = [sum(row[i] * y for row, y in zip(rows, ys)) for i in range(3)]
    coefficients = solve(normal, rhs)
    residuals = [
        y - sum(c * x for c, x in zip(coefficients, row)) for row, y in zip(rows, ys)
    ]
    dof = len(rows) - 3
    if dof <= 0:
        raise ValueError("insufficient fit rows")
    sigma2 = sum(value * value for value in residuals) / dof
    inverse = invert(normal)
    covariance = [[sigma2 * value for value in row] for row in inverse]
    slope_se = math.sqrt(max(covariance[1][1], 0.0))
    slope = coefficients[1]
    return {
        "c0_ms": coefficients[0],
        "c1_ms_per_token": coefficients[1],
        "c2_ms_per_token_squared": coefficients[2],
        "slope_se": slope_se,
        "slope_relative_se": slope_se / abs(slope) if slope else None,
        "control_pass": (
            slope_se / abs(slope) <= MAX_RELATIVE_SLOPE_SE if slope else False
        ),
        "n": len(rows),
        "dof": dof,
        "uncertainty_method": "quadratic OLS on the named rep set; raw-wall residual covariance",
    }


def relative_range(values):
    if not values or max(values) <= 0:
        return None
    return (max(values) - min(values)) / max(values)


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 29a2 terminal",
        "",
        "Provenance: probe_md5={}; analyze_md5={}; fit_lib_md5={}; wheel_so_md5={}; prompt_md5={}. State label=cache-warm; default pin; one process.".format(
            *tuple(
                prov.get(k, "missing")
                for k in (
                    "probe_md5",
                    "analyze_md5",
                    "fit_lib_md5",
                    "wheel_so_md5",
                    "prompt_md5",
                )
            )
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
    ]
    for row in result.get("round_records", []):
        lines.append(
            "ROUND_REP round=%d T=%d wall_ms=%.6f evictions=%s active_before_bytes=%s active_after_bytes=%s peak_after_bytes=%s cache_after_bytes=%s stream_sha=%s error=%s."  # noqa: UP031
            % (
                row["round"],
                row["T"],
                row["wall_ms"],
                row.get("evictions"),
                row.get("active_before_bytes"),
                row.get("active_after_bytes"),
                row.get("peak_after_bytes"),
                row.get("cache_after_bytes"),
                row.get("stream_sha"),
                row.get("error", "none"),
            )
        )
    for arm in result.get("aggregate", []):
        lines.append(
            "AGGREGATE T=%d n=%d median_ms=%s spread_ms=%s active_before_bytes=%s active_before_relative_range=%s state_diverged=%s."  # noqa: UP031
            % (
                arm["T"],
                arm["n"],
                arm["median_ms"],
                arm["spread_ms"],
                arm["active_before_bytes"],
                arm["active_before_relative_range"],
                arm["state_diverged"],
            )
        )
    if "position_term_P_ms" in result:
        lines.append(
            "POSITION_TERM P_ms={}; per_T={}; definition=mean(last-round wall minus first-round wall within each T).".format(
                result["position_term_P_ms"], result.get("position_per_T_ms")
            )
        )
    if result.get("t978_gate"):
        gate = result["t978_gate"]
        lines.append(
            "T978_REPRODUCTION: reference_ms={:.4f} scatter_ms={:.2f} measured_ms={} delta_ms={} pass={}.".format(
                REFERENCE_MS,
                SCATTER_MS,
                gate.get("measured_ms"),
                gate.get("delta_ms"),
                gate.get("pass"),
            )
        )
    if result.get("fit_pooled"):
        fit = result["fit_pooled"]
        lines.append(
            "FIT_POOLED: c0_ms=%.6f; c1=%.9f; c2=%.12f; relative_se=%s; control_pass=%s; n=%d; dof=%d."  # noqa: UP031
            % (
                fit["c0_ms"],
                fit["c1_ms_per_token"],
                fit["c2_ms_per_token_squared"],
                fit["slope_relative_se"],
                fit["control_pass"],
                fit["n"],
                fit["dof"],
            )
        )
    for fit in result.get("fit_rounds", []):
        lines.append(
            "FIT_ROUND round=%d: c0_ms=%.6f; c1=%.9f; c2=%.12f; relative_se=%s; control_pass=%s; n=%d; dof=%d."  # noqa: UP031
            % (
                fit["round"],
                fit["c0_ms"],
                fit["c1_ms_per_token"],
                fit["c2_ms_per_token_squared"],
                fit["slope_relative_se"],
                fit["control_pass"],
                fit["n"],
                fit["dof"],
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
        raise SystemExit("usage: r29a2_analyze.py RAW_OUT_DIR")
    out = Path(sys.argv[1])
    session_path = out / "session.log"
    session = session_path.read_text(errors="replace") if session_path.exists() else ""
    prov = provenance()
    result = {"status": "INSTRUMENT_VOID", "round_records": [], "aggregate": []}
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
    result["round_records"] = records
    valid = (
        data.get("complete") is True
        and not data.get("session_stopped")
        and data.get("wheel_so_md5") == EXPECTED_SO_MD5
        and data.get("pin_env") == "default"
        and data.get("full_prompt_sha256") == EXPECTED_FULL_PROMPT_SHA
        and len(data.get("warmup", [])) == 3
        and all(rec.get("discarded") is True for rec in data.get("warmup", []))
        and len(rounds) == 3
        and all(
            tuple(entry.get("order", [])) == order
            for entry, (_round, order) in zip(rounds, ROUNDS)
        )
        and len(records) == 12
        and not any("error" in rec for rec in records)
        and data.get("output_gate", {}).get("match") is True
    )
    if not valid:
        result["error"] = (
            "warm process completeness, prompt, wheel, pin, rotation, output-gate, or error gate failed"
        )
        write_outputs(out, result, prov, session)
        return
    by_t = {t: [] for t in TS}
    for rec in records:
        by_t[rec["T"]].append(rec)
    aggregate = []
    state_diverged = False
    position_per_t = {}
    for t in TS:
        rows = sorted(by_t[t], key=lambda rec: rec["round"])
        if [rec["round"] for rec in rows] != [1, 2, 3]:
            result["error"] = "T=%d does not have one rep in each round" % t  # noqa: UP031
            write_outputs(out, result, prov, session)
            return
        walls = [rec["wall_ms"] for rec in rows]
        active = [rec.get("active_before_bytes", 0) for rec in rows]
        relative = relative_range(active)
        diverged = relative is not None and relative > STATE_REL_TOLERANCE
        state_diverged = state_diverged or diverged
        position_per_t[str(t)] = walls[-1] - walls[0]
        aggregate.append(
            {
                "T": t,
                "n": len(walls),
                "median_ms": statistics.median(walls),
                "spread_ms": max(walls) - min(walls),
                "walls_ms": walls,
                "active_before_bytes": active,
                "active_before_relative_range": relative,
                "state_diverged": diverged,
            }
        )
    result["aggregate"] = aggregate
    result["position_per_T_ms"] = position_per_t
    result["position_term_P_ms"] = statistics.mean(position_per_t.values())
    medians = {arm["T"]: arm["median_ms"] for arm in aggregate}
    monotonic = all(medians[a] < medians[b] for a, b in itertools.pairwise(TS))
    result["monotonic"] = monotonic
    result["state_diverged"] = state_diverged
    delta = medians[978] - REFERENCE_MS
    result["t978_gate"] = {
        "reference_ms": REFERENCE_MS,
        "scatter_ms": SCATTER_MS,
        "measured_ms": medians[978],
        "delta_ms": delta,
        "pass": abs(delta) <= SCATTER_MS,
    }
    try:
        result["fit_pooled"] = fit_walls(records)
        result["fit_rounds"] = [
            dict(fit_walls(entry["arms"]), round=entry["round"]) for entry in rounds
        ]
    except (ValueError, ZeroDivisionError) as exc:
        result["error"] = f"fit error: {exc}"
        write_outputs(out, result, prov, session)
        return
    reads = []
    action = []
    if not result["t978_gate"]["pass"]:
        result["status"] = "DIFFERENT_STATE"
        result["error"] = "T=978 warm-state reproduction gate failed"
    elif state_diverged:
        result["status"] = "INSTRUMENT_FINDING_FINAL"
        reads.append("ARM_STATE_BYTE_DIVERGENCE")
        if not monotonic:
            reads.append("NON_MONOTONIC_WARM_STATE")
        action.append("sampled in-model timer build; no third attempt")
    elif medians[489] >= 200:
        result["status"] = "LENGTH_DEPENDENT_978_CLASSES_NEXT"
        reads.append("WARM_JUMP_AT_489")
        if not monotonic:
            reads.append("NON_MONOTONIC_WARM_STATE")
        action.append("price attention core and the 978-row output projection next")
    elif not monotonic:
        result["status"] = "INSTRUMENT_FINDING_FINAL"
        reads.append("NON_MONOTONIC_WARM_STATE")
        action.append("sampled in-model timer build; no third attempt")
    elif 65 <= medians[489] <= 95:
        fits = [result["fit_pooled"]] + result["fit_rounds"]
        if all(fit["control_pass"] for fit in fits):
            result["status"] = "FIT_CACHE_WARM"
            reads.append("USABLE_WARM_STATE")
            action.append("publish fit with cache-warm state label and both rep sets")
        else:
            result["status"] = "INSTRUMENT_FINDING_FINAL"
            reads.append("SLOPE_SE_CONTROL_FAILED")
            action.append("sampled in-model timer build; no third attempt")
    else:
        result["status"] = "INSTRUMENT_FINDING_FINAL"
        reads.append("WARM_STATE_OUTSIDE_PREREGISTERED_BANDS")
        action.append("sampled in-model timer build; no third attempt")
    result["reads"] = reads
    result["action"] = "; ".join(action)
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
