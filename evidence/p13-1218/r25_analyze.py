#!/usr/bin/env python3
"""Round 25 offline layer-scaling fit, uncertainty control, and terminal."""

import hashlib
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

ACCEPTED_MS = 154.119
FLOOR_MS = 20.26
EIGHTY_LINE_GAP_MS = 26.9
MAX_RELATIVE_SLOPE_SE = 0.05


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


def fit_ols(xs, ys):
    n = len(xs)
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    dof = n - 2
    slope_se = (
        math.sqrt((sum(r * r for r in residuals) / dof) / denominator)
        if dof > 0 and denominator > 0
        else None
    )
    relative_se = slope_se / abs(slope) if slope_se is not None and slope else None
    return {
        "intercept_ms": intercept,
        "slope_ms_per_layer": slope,
        "slope_se": slope_se,
        "slope_relative_se": relative_se,
        "n": n,
        "uncertainty_method": "OLS on arm medians; centered denominator; df=n-2",
    }


def all_five_uncertainty(arms, fit):
    """Cloudy's all-five control: raw walls around the all-rep median fit.

    The slope and intercept come from the four all-rep arm medians. The 20 raw
    walls supply the residual sum of squares. The denominator is uncentered
    sum(x^2), with df=20-2; this reproduces the cope-check's 88% cross-check.
    """
    xs = []
    residuals = []
    for L in (1, 8, 16, 32):
        for wall in arms[str(L)]["walls_ms"]:
            xs.append(float(L))
            residuals.append(
                wall - (fit["intercept_ms"] + fit["slope_ms_per_layer"] * L)
            )
    dof = len(xs) - 2
    denominator = sum(x * x for x in xs)
    slope_se = math.sqrt((sum(r * r for r in residuals) / dof) / denominator)
    return slope_se, slope_se / abs(fit["slope_ms_per_layer"])


def write_outputs(out, result, prov, session):
    result = dict(result)
    result["provenance"] = prov
    result["machine_time"] = machine_time(session)
    (out / "fit.json").write_text(json.dumps(result, indent=2) + "\n")
    timing = result["machine_time"]
    lines = [
        "# ROUND 25 terminal",
        "",
        "Provenance: tool_md5={}; analyze_md5={}; flagfile_md5={}; wheel_so_md5={}; prompt_md5={}. Configuration overrides=none.".format(
            prov.get("tool_md5", "missing"),
            prov.get("analyze_md5", "missing"),
            prov.get("flagfile_md5", "missing"),
            prov.get("wheel_so_md5", "missing"),
            prov.get("prompt_md5", "missing"),
        ),
        "Machine time: start={}; done={}; seconds={}.".format(
            timing["start"], timing["done"], timing["seconds"]
        ),
    ]
    for L in (32, 16, 8, 1):
        arm = result.get("arms", {}).get(str(L))
        if not arm:
            lines.append("ARM L=%d status=MISSING." % L)  # noqa: UP031
            continue
        lines.append(
            "ARM L=%d median_ms=%.3f steady_median_ms=%.3f spread_ms=%.3f readback_layers=%d loaded_config_layers=%d parameter_count=%d evictions=%s stream_stable=%s gate_match=%s valid=%s."  # noqa: UP031
            % (
                L,
                arm["median_ms"],
                arm["steady_median_ms"],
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
        lines.append("ARM_REPS L=%d walls_ms=%s." % (L, arm["walls_ms"]))  # noqa: UP031
    if "l32_reproduction" in result:
        lines.append(
            "L32_REPRODUCTION: accepted_ms={:.3f} floor_ms={:.2f} reproduction={}.".format(
                ACCEPTED_MS, FLOOR_MS, result["l32_reproduction"]
            )
        )
    fit = result.get("fit")
    if fit:
        lines.append(
            "FIT: status={}; a_ms={:.6f}; b_ms_per_layer={:.6f}; slope_se={:.6f}; relative_se={:.6f}; monotonic={}; read={}; depth_32_work_ms={:.6f}; eighty_line_gap_ms={:.1f}; uncertainty_method={}.".format(
                result.get("status", "UNKNOWN"),
                fit["intercept_ms"],
                fit["slope_ms_per_layer"],
                fit["slope_se"],
                fit["slope_relative_se"],
                fit["monotonic"],
                fit["read"],
                fit["depth_32_work_ms"],
                EIGHTY_LINE_GAP_MS,
                fit["uncertainty_method"],
            )
        )
    else:
        lines.append(
            "FIT: status={}; no fit published. error={}.".format(
                result.get("status", "UNKNOWN"), result.get("error", "none")
            )
        )
    crosscheck = result.get("crosscheck")
    if crosscheck:
        lines.append(
            "ALL_FIVE_CROSSCHECK: status={}; a_ms={:.6f}; b_ms_per_layer={:.6f}; slope_se={:.6f}; relative_se={:.6f}; accepted={}; reason={}; uncertainty_method={}.".format(
                crosscheck.get("status", "UNKNOWN"),
                crosscheck["intercept_ms"],
                crosscheck["slope_ms_per_layer"],
                crosscheck["slope_se"],
                crosscheck["slope_relative_se"],
                crosscheck.get("accepted", False),
                crosscheck.get("reason", "none"),
                crosscheck["uncertainty_method"],
            )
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
        path = out / ("L%d.json" % L)  # noqa: UP031
        if not path.exists():
            result["error"] = "missing L%d result" % L  # noqa: UP031
            write_outputs(out, result, prov, session)
            return
        data = json.loads(path.read_text())
        walls = data["walls_ms"]
        steady_walls = data.get("steady", {}).get("walls_ms", walls[1:])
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
            "steady_median_ms": data.get("steady", {}).get(
                "median_ms", data["median_ms"]
            ),
            "spread_ms": data["spread_ms"],
            "walls_ms": walls,
            "steady_walls_ms": steady_walls,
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
    all_y = [arm["median_ms"] for arm in ordered]
    steady_y = [arm["steady_median_ms"] for arm in ordered]
    all_fit = fit_ols(xs, all_y)
    steady_fit = fit_ols(xs, steady_y)
    all_fit["monotonic"] = all(a < b for a, b in itertools.pairwise(all_y))
    steady_fit["monotonic"] = all(a < b for a, b in itertools.pairwise(steady_y))
    if not steady_fit["monotonic"] or steady_fit["slope_ms_per_layer"] <= 0:
        result["error"] = "non-monotonic steady wall or non-positive slope"
        write_outputs(out, result, prov, session)
        return
    slope_se, relative_se = all_five_uncertainty(result["arms"], all_fit)
    all_fit["slope_se"] = slope_se
    all_fit["slope_relative_se"] = relative_se
    all_fit["uncertainty_method"] = (
        "20 raw walls around the all-rep median-fit line; uncentered sum(x^2); df=18"
    )
    all_fit["accepted"] = relative_se <= MAX_RELATIVE_SLOPE_SE
    all_fit["status"] = "CROSSCHECK" if all_fit["accepted"] else "REJECTED"
    all_fit["reason"] = (
        "none" if all_fit["accepted"] else "SLOPE_UNCERTAINTY_GT_5_PERCENT"
    )
    for fit in (all_fit, steady_fit):
        fit["read"] = (
            "FIXED_COST_TARGET" if fit["intercept_ms"] >= 20 else "PER_LAYER_TARGET"
        )
        fit["depth_32_work_ms"] = fit["slope_ms_per_layer"] * 32
        fit["eighty_line_gap_ms"] = EIGHTY_LINE_GAP_MS
    steady_fit["accepted"] = steady_fit["slope_relative_se"] <= MAX_RELATIVE_SLOPE_SE
    result["crosscheck"] = all_fit
    result["fit"] = steady_fit
    if steady_fit["accepted"]:
        result["status"] = "FIT"
    else:
        result["status"] = "FIT_REJECTED"
        result["error"] = "steady slope uncertainty exceeds 5%"
    write_outputs(out, result, prov, session)


if __name__ == "__main__":
    main()
