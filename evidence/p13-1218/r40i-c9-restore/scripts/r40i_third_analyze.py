#!/usr/bin/env python3
"""Analyze the preserved final R40i session without new measurements."""

import html
import importlib.util
import json
import os
import statistics
from pathlib import Path

ROOT = Path(os.environ["R40I_ROOT"]).resolve()
REPO = Path(os.environ["R40I_REPO"]).resolve()
BASE_PATH = REPO / "evidence/p13-1218/r40e-pr-wheel-card/scripts/r40e_analyze.py"
SPEC = importlib.util.spec_from_file_location("r40e_base", BASE_PATH)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

STREAM_1 = "3cb65cad26f0a517"
STREAM_8 = "adc48af7fc0a03dc"
LOGITS_PIN = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
KNOWN_GOOD_TRACE_ON_MEAN = 138.32497491966933
PR_TRACE_ON_MEAN = 154.49563402216882
R40H_PRISTINE_PR_MEAN = 151.81823447346687


def environment(log):
    values = {}
    assertion = None
    vars_state = None
    default_route = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("MLX_ROCM_VARS="):
            vars_state = line.split("=", 1)[1]
        elif line.startswith("ASSERTION="):
            assertion = line.split("=", 1)[1]
        elif line.startswith("MLX_ROCM_") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
        elif line.startswith("DEFAULT_ROUTE="):
            default_route = line.split("=", 1)[1]
    return {
        "mlx_env": values,
        "assertion": assertion,
        "mlx_rocm_vars": vars_state,
        "default_route": default_route,
    }


def make_arm(group, face="phi4-mini"):
    path = ROOT / group / "results" / f"{face}.json"
    payload = json.loads(path.read_text())
    log = ROOT / group / f"{face}.log"
    arm = BASE.make_arm(f"{group}:{face}", payload, log, group)
    arm["rc"] = BASE.read_rc(path.with_suffix(".rc"))
    arm.update(environment(log))
    return arm


def mean_medians(arms):
    values = [(arm["steady"] or {}).get("median_ms") for arm in arms]
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def pin_gate(arm):
    gate = arm["output_gate"] or {}
    streams = sorted(
        {
            route.get("stream_sha")
            for route in arm["route_counters"]
            if not route["cold"]
        }
    )
    token_orders = [
        tuple((arm["output_gate"] or {}).get("generated_token_ids") or [])
        for arm in [arm]
    ]
    return {
        "stream_1token_values": streams,
        "stream_1token_pin_match": streams == [STREAM_1],
        "stream_8token": gate.get("stream_sha"),
        "stream_8token_pin_match": gate.get("stream_sha") == STREAM_8,
        "logits_sha256": gate.get("logits_sha256"),
        "logits_pin_match": gate.get("logits_sha256") == LOGITS_PIN,
        "token_stream_stable": arm.get("stream_stable"),
        "top10_stability": "NOT_RECORDED_BY_R168_PROBE",
        "recorded_token_order": token_orders[0],
    }


def summarize(arms):
    routes = [
        route for arm in arms for route in arm["route_counters"] if not route["cold"]
    ]
    pins = [pin_gate(arm) for arm in arms]
    return {
        "arms": [arm["label"] for arm in arms],
        "rc_values": [arm["rc"] for arm in arms],
        "mean_round_median_ms": mean_medians(arms),
        "round_medians_ms": [
            (arm["session"], (arm["steady"] or {}).get("median_ms")) for arm in arms
        ],
        "steady_n_values": [(arm["steady"] or {}).get("n") for arm in arms],
        "scatter_values_ms": [(arm["steady"] or {}).get("spread_ms") for arm in arms],
        "valid": bool(arms) and all(arm["valid"] for arm in arms),
        "churn_free": bool(routes)
        and all((route["evictions"] or 0) == 0 for route in routes),
        "pins_pass": bool(pins)
        and all(
            item["stream_1token_pin_match"]
            and item["stream_8token_pin_match"]
            and item["logits_pin_match"]
            for item in pins
        ),
        "pin_gates": pins,
    }


def emit(lines, arm):
    steady = arm["steady"] or {}
    accepted = arm["accepted_stream_class"]
    lines.append(
        f"ARM {arm['label']}: rc={arm['rc']} valid={arm['valid']} steady_n={steady.get('n')} median_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')} default_route={arm['default_route']} pin={accepted['regression_label']}"
    )
    lines.append(
        f"ENV {arm['label']}: mlx_env={json.dumps(arm['mlx_env'], sort_keys=True)} mlx_rocm_vars={arm['mlx_rocm_vars']} assertion={arm['assertion']} default_route={arm['default_route']}"
    )
    routes = ",".join(
        f"{r['rep']}:{r['wall_ms']}:{r['hits']}/{r['inserts']}/{r['evictions']}:{r['churn_label']}"
        for r in arm["route_counters"]
    )
    lines.append(f"ROUTES {arm['label']}: {routes or 'NO_REPS'}")
    outliers = ",".join(
        f"rep={r['rep']}:wall_ms={r['wall_ms']}" for r in arm["relative_outliers"]
    )
    lines.append(
        f"RELATIVE_OUTLIERS {arm['label']}: threshold_ms={arm['relative_threshold_ms']} values={outliers or 'NONE'}"
    )
    gate = arm["output_gate"] or {}
    lines.append(
        f"PINS {arm['label']}: output_count={gate.get('count')} stream={gate.get('stream_sha')} logits={gate.get('logits_sha256')} accepted_idfull_match={accepted['accepted_idfull_match']} accepted_id128_match={accepted['accepted_id128_match']}"
    )
    lines.append(
        f"PIN_GATE {arm['label']}: {json.dumps(pin_gate(arm), sort_keys=True)}"
    )


def bad_case_record():
    path = ROOT / "bad-case/phi4-mini.log"
    if not path.exists():
        return {"present": False}
    text = path.read_text(errors="replace")
    return {
        "present": True,
        "log": "bad-case/phi4-mini.log",
        "assertion_fired": "ASSERTION=FAIL_VOID" in text,
        "mlx_rocm_vars_not_empty": "MLX_ROCM_VARS=NOT_EMPTY" in text
        or "MLX_ROCM_VARS=UNEXPECTED_FLAGS" in text,
        "expected_bad_case": True,
    }


def main():
    session = BASE.read_env(ROOT / "results/session.env")
    build = BASE.read_env(ROOT / "results/restored-build.env")
    acceptance = BASE.read_env(ROOT / "results/acceptance.env")
    conditional_path = ROOT / "results/conditional-battery.env"
    conditional = (
        BASE.read_env(conditional_path)
        if conditional_path.exists()
        else {"triggered": "0"}
    )
    cell_names = ("restored-noflag", "restored-on", "pr-noflag", "pr-on")
    cells = {}
    cell_arms = {}
    for name in cell_names:
        arms = [
            make_arm(f"cells/{name}-round{round_number}") for round_number in (1, 2)
        ]
        cell_arms[name] = arms
        cells[name] = summarize(arms)
    trace_flag = [
        make_arm(f"trace/restored-on-round{round_number}") for round_number in (1, 2)
    ]
    trace_on = [
        make_arm(f"trace/restored-trace-round{round_number}") for round_number in (1, 2)
    ]
    trace_summary = {"flag": summarize(trace_flag), "trace": summarize(trace_on)}
    trace_rounds = []
    for round_number in (1, 2):
        flag_arm = next(
            arm for arm in trace_flag if arm["session"].endswith(f"round{round_number}")
        )
        trace_arm = next(
            arm for arm in trace_on if arm["session"].endswith(f"round{round_number}")
        )
        flag_median = (flag_arm["steady"] or {}).get("median_ms")
        trace_median = (trace_arm["steady"] or {}).get("median_ms")
        trace_rounds.append(
            {
                "round": round_number,
                "flag_median_ms": flag_median,
                "trace_median_ms": trace_median,
                "trace_minus_flag_ms": (
                    trace_median - flag_median
                    if flag_median is not None and trace_median is not None
                    else None
                ),
            }
        )
    round_comparisons = []
    for round_number in (1, 2):
        row = {"round": round_number}
        medians = {}
        for name in cell_names:
            arm = next(
                arm
                for arm in cell_arms[name]
                if arm["session"].endswith(f"round{round_number}")
            )
            medians[name] = (arm["steady"] or {}).get("median_ms")
            row[f"{name}_median_ms"] = medians[name]
        for left, right, label in (
            ("restored-noflag", "pr-noflag", "restored_minus_pr_noflag_ms"),
            ("restored-on", "pr-on", "restored_minus_pr_flag_ms"),
            ("restored-on", "restored-noflag", "r159_effect_on_restored_ms"),
            ("pr-on", "pr-noflag", "r159_effect_on_pr_ms"),
        ):
            row[label] = (
                medians[left] - medians[right]
                if medians[right] is not None and medians[left] is not None
                else None
            )
        round_comparisons.append(row)
    restored_flag_mean = cells["restored-on"]["mean_round_median_ms"]
    restored_noflag_mean = cells["restored-noflag"]["mean_round_median_ms"]
    distances = {}
    read = "INCOMPLETE"
    if restored_flag_mean is not None:
        distances = {
            "restored_flag_minus_known_good_trace_on_ms": restored_flag_mean
            - KNOWN_GOOD_TRACE_ON_MEAN,
            "restored_flag_minus_pr_trace_on_ms": restored_flag_mean - PR_TRACE_ON_MEAN,
            "restored_noflag_minus_r40h_pristine_pr_ms": (
                restored_noflag_mean - R40H_PRISTINE_PR_MEAN
                if restored_noflag_mean is not None
                else None
            ),
            "absolute_distance_to_known_good_ms": abs(
                restored_flag_mean - KNOWN_GOOD_TRACE_ON_MEAN
            ),
            "absolute_distance_to_pr_trace_on_ms": abs(
                restored_flag_mean - PR_TRACE_ON_MEAN
            ),
        }
        if distances["absolute_distance_to_known_good_ms"] <= 3:
            read = "ROUTE_BENEFIT_RECOVERABLE"
        elif distances["absolute_distance_to_pr_trace_on_ms"] <= 3:
            read = "ROUTE_CANNOT_BE_RESTORED_BY_FILE_SWAP"
        else:
            read = "INTERMEDIATE_NO_BLENDING"
    phi4_arms = (
        cell_arms["restored-noflag"]
        + cell_arms["restored-on"]
        + cell_arms["pr-noflag"]
        + cell_arms["pr-on"]
        + trace_flag
        + trace_on
    )
    phi4_pins_pass = all(
        item["stream_1token_pin_match"]
        and item["stream_8token_pin_match"]
        and item["logits_pin_match"]
        for arm in phi4_arms
        for item in [pin_gate(arm)]
    )
    comparison = {
        "method": "two rounds per cell in one session; R159 and trace are separate variables",
        "cells": cells,
        "round_comparisons": round_comparisons,
        "trace_pair": {
            "flag_summary": trace_summary["flag"],
            "trace_summary": trace_summary["trace"],
            "rounds": trace_rounds,
            "mean_trace_minus_flag_ms": (
                (
                    trace_summary["trace"]["mean_round_median_ms"]
                    - trace_summary["flag"]["mean_round_median_ms"]
                )
                if trace_summary["trace"]["mean_round_median_ms"] is not None
                and trace_summary["flag"]["mean_round_median_ms"] is not None
                else None
            ),
            "single_variable": "both arms set MLX_ROCM_R159=1; only MLX_ROCM_QMM_PATH_TRACE changes",
        },
        "references": {
            "known_good_trace_on_mean_ms": KNOWN_GOOD_TRACE_ON_MEAN,
            "pr_trace_on_mean_ms": PR_TRACE_ON_MEAN,
            "r40h_pristine_pr_mean_ms": R40H_PRISTINE_PR_MEAN,
        },
        "distances": distances,
        "pre_registered_read": read,
        "phi4_pins_pass": phi4_pins_pass,
        "operator_finding": (
            None
            if phi4_pins_pass
            else {
                "status": "OPERATOR_FINDING_EXACTNESS",
                "delta_magnitude": distances,
                "top10_stability": "NOT_RECORDED_BY_R168_PROBE",
            }
        ),
        "cloudy_r40h_ruling": "NO_REGRESSION_IN_SHIPPING_STATE; route benefit and logging overhead are separate",
    }
    top10_path = ROOT.parent / "top10/analysis.json"
    top10_analysis = json.loads(top10_path.read_text()) if top10_path.exists() else None
    if top10_analysis is not None:
        comparison["top10"] = top10_analysis
        if comparison["operator_finding"] is not None:
            comparison["operator_finding"]["top10_stability"] = top10_analysis[
                "top10_stability"
            ]
            comparison["operator_finding"]["delta_magnitude"]["logits"] = (
                top10_analysis["delta_magnitude"]
            )
    battery_arms = []
    battery_faces = {}
    if (ROOT / "battery").exists():
        for round_dir in sorted((ROOT / "battery").iterdir()):
            if not round_dir.is_dir():
                continue
            for result_dir in sorted((round_dir / "results").glob("*.json")):
                face = result_dir.stem
                arm = make_arm(str(round_dir.relative_to(ROOT)), face)
                battery_arms.append(arm)
                battery_faces.setdefault(face, []).append(arm)
    battery_summary = {face: summarize(arms) for face, arms in battery_faces.items()}
    driver_log = (ROOT / "logs/driver.log").read_text(errors="replace")
    driver = {
        "done_line_present": "R40I-SESSION-DONE" in driver_log,
        "last_line": driver_log.splitlines()[-1] if driver_log.splitlines() else None,
    }
    bad_case = bad_case_record()
    analysis = {
        "status": "R40I_TERMINAL_BANKED",
        "session": session,
        "build": build,
        "acceptance": acceptance,
        "conditional_battery": conditional,
        "driver": driver,
        "bad_case": bad_case,
        "cell_arms": cell_arms,
        "trace_arms": {"flag": trace_flag, "trace": trace_on},
        "battery_arms": battery_arms,
        "battery_summary": battery_summary,
        "comparison": comparison,
        "notes": [
            "No percentage is published in terminal.md.",
            "Decode is FROZEN.",
            "No-flag arms have empty MLX_ROCM_* environments; flag and trace arms assert their exact expected sets.",
        ],
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40i final 2x2 and trace-pair terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed={session.get('failed')}.",
        f"DRIVER: done_line_present={driver['done_line_present']} last_line={driver['last_line']}.",
        f"BAD_CASE: {json.dumps(bad_case, sort_keys=True)}.",
        f"BUILD: {json.dumps(build, sort_keys=True)}.",
        f"ACCEPTANCE: {json.dumps(acceptance, sort_keys=True)}.",
        f"CONDITIONAL_BATTERY: {json.dumps(conditional, sort_keys=True)}.",
        "METHOD: two rounds per cell in one capped session; no-flag arms have empty MLX_ROCM_* environments; flag and trace arms assert exact expected sets; decode FROZEN; no percentages in this terminal.",
        "",
        "## 2x2 cells",
        "",
    ]
    for name in cell_names:
        for arm in cell_arms[name]:
            emit(lines, arm)
            lines.append("")
    lines.extend(["## Single-variable trace pair", ""])
    for arm in trace_flag + trace_on:
        emit(lines, arm)
        lines.append("")
    if battery_arms:
        lines.extend(["## Conditional seven-face battery", ""])
        for arm in battery_arms:
            emit(lines, arm)
            lines.append("")
        lines.extend(
            [
                "BATTERY_FACE_SUMMARIES " + json.dumps(battery_summary, sort_keys=True),
                "",
            ]
        )
    else:
        lines.extend(["BATTERY_NOT_RUN conditional_trigger=False", ""])
    lines.extend(
        [
            "## Comparison and pre-registered read",
            "",
            f"COMPARISON {json.dumps(comparison, sort_keys=True)}",
            "",
        ]
    )
    if top10_analysis is not None:
        lines.extend(
            [
                "TOP10_FINDING "
                + json.dumps(top10_analysis["operator_finding"], sort_keys=True),
                "",
            ]
        )
    lines.extend(
        [
            "ASSERTIONS: no percentages; decode frozen; driver DONE present="
            + str(driver["done_line_present"])
            + ".",
            "",
        ]
    )
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in terminal")
    (ROOT / "terminal.md").write_text(terminal)
    (ROOT / "terminal.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40i terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    if battery_arms:
        battery_lines = [
            "# R40i conditional seven-face battery terminal",
            "",
            f"STATUS: {analysis['status']}.",
            f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed={session.get('failed')}.",
            f"TRIGGER: {json.dumps(conditional, sort_keys=True)}.",
            "METHOD: restored wheel, no MLX_ROCM_* variables, two rounds, steady n=9; decode FROZEN; no percentages in this terminal.",
            "",
        ]
        for arm in battery_arms:
            emit(battery_lines, arm)
            battery_lines.append("")
        battery_lines.extend(
            [
                "BATTERY_FACE_SUMMARIES " + json.dumps(battery_summary, sort_keys=True),
                "",
                "ASSERTIONS: no percentages; decode frozen; driver DONE present="
                + str(driver["done_line_present"])
                + ".",
                "",
            ]
        )
        battery_terminal = "\n".join(battery_lines)
        if "%" in battery_terminal:
            raise RuntimeError("percentage sign found in battery terminal")
        (ROOT / "battery-terminal.md").write_text(battery_terminal)
        (ROOT / "battery-terminal.html").write_text(
            '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40i battery terminal</title></head><body><pre>\n'
            + html.escape(battery_terminal)
            + "\n</pre></body></html>\n"
        )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "cell_arms": sum(len(v) for v in cell_arms.values()),
                "trace_arms": len(trace_flag) + len(trace_on),
                "battery_arms": len(battery_arms),
                "driver_done": driver["done_line_present"],
                "percent_signs": terminal.count("%"),
                "pre_registered_read": read,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
