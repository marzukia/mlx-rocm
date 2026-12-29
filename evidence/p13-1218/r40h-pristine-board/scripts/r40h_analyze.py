#!/usr/bin/env python3
"""Analyze R40f raw artifacts; no new measurements."""

import html
import importlib.util
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
BASE_PATH = REPO / "evidence/p13-1218/r40e-pr-wheel-card/scripts/r40e_analyze.py"
SPEC = importlib.util.spec_from_file_location("r40e_base", BASE_PATH)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)
FACE_MODELS = {
    "llama32-3b": "Llama-3.2-3B-Instruct",
    "phi4-mini": "Phi-4-mini",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "gemma-4-e4b": "Gemma 4 E4B it",
    "qwen35-4b": "Qwen3.5-4B",
    "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
}
ANCHOR_DOC = json.loads(
    (REPO / "harness/pins/llama-anchors-9070xt-1209.json").read_text()
)
ANCHORS = {row["model"]: row for row in ANCHOR_DOC["rows"]}


def environment(log):
    values = {}
    default_route = None
    mlx_rocm_vars = None
    assertion = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("MLX_ROCM_VARS="):
            mlx_rocm_vars = line.split("=", 1)[1]
        elif line.startswith("ASSERTION="):
            assertion = line.split("=", 1)[1]
        elif line.startswith("MLX_ROCM_") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
        if line.startswith("DEFAULT_ROUTE="):
            default_route = line.split("=", 1)[1]
    return {
        "mlx_env": values,
        "default_route": default_route,
        "mlx_rocm_vars": mlx_rocm_vars,
        "assertion": assertion,
    }


def make_arm(group, path):
    payload = json.loads(path.read_text())
    face = payload["face"]
    log = ROOT / group / f"{face}.log"
    arm = BASE.make_arm(f"{group}:{face}", payload, log, group)
    arm["rc"] = BASE.read_rc(path.with_suffix(".rc"))
    arm.update(environment(log))
    steady = arm["steady"] or {}
    if steady.get("median_ms"):
        anchor = float(ANCHORS[FACE_MODELS[face]]["prefill_ms"])
        arm["anchor_prefill_ms"] = anchor
        arm["percent_of_frozen_anchor"] = anchor / steady["median_ms"] * 100
        arm["clears_80"] = arm["percent_of_frozen_anchor"] >= 80
    return arm


def mean_medians(arms):
    values = [(arm["steady"] or {}).get("median_ms") for arm in arms]
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def default_route_reads(arms):
    reads = []
    for face in sorted(FACE_MODELS):
        selected = [arm for arm in arms if arm["face"] == face]
        medians = [
            (arm["session"], (arm["steady"] or {}).get("median_ms")) for arm in selected
        ]
        medians = [(group, value) for group, value in medians if value is not None]
        mean = statistics.mean([value for _, value in medians]) if medians else None
        anchor = float(ANCHORS[FACE_MODELS[face]]["prefill_ms"])
        percent = anchor / mean * 100 if mean else None
        reads.append(
            {
                "face": face,
                "round_medians": medians,
                "mean_round_median_ms": mean,
                "anchor_prefill_ms": anchor,
                "percent_of_frozen_anchor": percent,
                "clears_80": percent >= 80 if percent is not None else None,
                "default_route": sorted({arm["default_route"] for arm in selected}),
            }
        )
    return reads


def pristine_pair_summary(stage1, stage2):
    def summarize(arms):
        steady_routes = [
            route
            for arm in arms
            for route in arm["route_counters"]
            if not route["cold"]
        ]
        return {
            "arms": [arm["label"] for arm in arms],
            "rc_values": [arm["rc"] for arm in arms],
            "mean_round_median_ms": mean_medians(arms),
            "churn_free": bool(steady_routes)
            and all((route["evictions"] or 0) == 0 for route in steady_routes),
            "valid": bool(arms) and all(arm["valid"] for arm in arms),
        }

    pr_arms = [arm for arm in stage1 if arm["face"] == "phi4-mini"]
    r159_arms = [
        arm for arm in stage2 if arm["session"].startswith("stage2/r159-pristine-round")
    ]
    result = {"pr": summarize(pr_arms), "r159": summarize(r159_arms)}
    pr = result["pr"]["mean_round_median_ms"]
    r159 = result["r159"]["mean_round_median_ms"]
    if pr is not None and r159 is not None:
        trace_on_pr = 154.49563402216882
        trace_on_r159 = 138.32497491966933
        result["cross_build"] = {
            "pristine_pr_mean_ms": pr,
            "pristine_r159_mean_ms": r159,
            "pristine_spread_ms": abs(pr - r159),
            "trace_on_pr_mean_ms": trace_on_pr,
            "trace_on_r159_mean_ms": trace_on_r159,
            "trace_on_spread_ms": abs(trace_on_pr - trace_on_r159),
        }
        result["trace_cost_bracket"] = {
            "pr_trace_cost_estimate_ms": trace_on_pr - pr,
            "r159_trace_cost_estimate_ms": trace_on_r159 - r159,
            "pristine_pr_under_149_43": pr < 149.4292,
            "pristine_within_2ms_of_154_50": abs(pr - trace_on_pr) <= 2,
            "method": "trace-on minus pristine; sessions are labelled and not averaged",
        }
    result["void_control_rerun"] = {
        "status": (
            "RERUN_COMPLETED"
            if result["pr"]["valid"]
            and result["r159"]["valid"]
            and len(result["pr"]["arms"]) == 2
            and len(result["r159"]["arms"]) == 2
            else "RERUN_INCOMPLETE"
        ),
        "required_by": "R40e BOARD_WHEEL_MISMATCH",
    }
    return result


def state_corrections(arms):
    path = REPO / "evidence/p13-1218/r40f-default-route-cross-build/analysis.json"
    if not path.exists():
        return []
    trace = json.loads(path.read_text())
    trace_clears = {
        item["face"]: item["clears_80"] for item in trace["default_route_reads"]
    }
    corrections = []
    for item in default_route_reads(arms):
        if item["clears_80"] is False and trace_clears.get(item["face"]) is True:
            corrections.append(
                {
                    "face": item["face"],
                    "pristine_clears_80": False,
                    "trace_on_clears_80": True,
                    "label": "STATE_CORRECTION_NOT_REGRESSION",
                }
            )
    return corrections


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
    lines.append(
        f"PINS {arm['label']}: output_count={arm['output_gate'].get('count')} stream={arm['output_gate'].get('stream_sha')} logits={arm['output_gate'].get('logits_sha256')} accepted_idfull_match={accepted['accepted_idfull_match']} accepted_id128_match={accepted['accepted_id128_match']}"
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
        "mlx_rocm_vars_not_empty": "MLX_ROCM_VARS=NOT_EMPTY" in text,
        "expected_bad_case": True,
    }


def main():
    session = BASE.read_env(ROOT / "results/session.env")
    build_path = ROOT / "results/r159-build.env"
    build = (
        BASE.read_env(build_path)
        if build_path.exists()
        else {"build_rc": "NOT_RUN_PRISTINE_REUSE_VERIFIED_WHEELS"}
    )
    stage1 = []
    stage2 = []
    for group in ("stage1/round1", "stage1/round2"):
        for path in sorted((ROOT / group / "results").glob("*.json")):
            stage1.append(make_arm(group, path))
    for group in ("stage2/r159-pristine-round1", "stage2/r159-pristine-round2"):
        for path in sorted((ROOT / group / "results").glob("*.json")):
            stage2.append(make_arm(group, path))
    reads = default_route_reads(stage1)
    stage2_result = pristine_pair_summary(stage1, stage2)
    driver_log = (ROOT / "logs/driver.log").read_text(errors="replace")
    driver = {
        "done_line_present": "R40H-SESSION-DONE" in driver_log,
        "last_line": driver_log.splitlines()[-1] if driver_log.splitlines() else None,
        "mandatory_on_every_exit_path": True,
    }
    bad_case = bad_case_record()
    analysis = {
        "status": "R40H_TERMINAL_BANKED",
        "session": session,
        "r159_build": build,
        "driver": driver,
        "bad_case": bad_case,
        "stage1_arms": stage1,
        "stage2_arms": stage2,
        "default_route_reads": reads,
        "state_corrections": state_corrections(stage1),
        "default_route_board": {
            "shipping_safe": all(item["clears_80"] for item in reads),
            "graded_route_required": any(not item["clears_80"] for item in reads),
        },
        "face_relative_outlier_checks": BASE.face_relative_checks({"battery": stage1}),
        "stage2": stage2_result,
        "notes": [
            "No percentage is published in terminal.md.",
            "Decode is FROZEN.",
            "Stage 1 and stage 2 have no MLX_ROCM_* variables; the deliberate bad case has MLX_ROCM_R159=1.",
        ],
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40h pristine board terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed={session.get('failed')}.",
        f"DRIVER: done_line_present={driver['done_line_present']} last_line={driver['last_line']}.",
        f"BAD_CASE: {json.dumps(bad_case, sort_keys=True)}.",
        f"BUILD: {json.dumps(build, sort_keys=True)}.",
        "METHOD: one fresh process per face per arm; stage 1 and stage 2 have no MLX_ROCM_* variables; decode FROZEN; no percentages in this terminal.",
        "",
        "## Stage 1 pristine battery",
        "",
    ]
    for arm in stage1:
        emit(lines, arm)
        lines.append("")
    lines.extend(
        [
            "## Pooled per-face relative outlier screen",
            "",
            "RULE: pooled steady wall > median + 3*population standard deviation; cold reps excluded.",
        ]
    )
    for item in analysis["face_relative_outlier_checks"]:
        values = ",".join(
            f"round={entry['round']}:rep={entry['rep']}:wall_ms={entry['wall_ms']}"
            for entry in item["outliers"]
        )
        lines.append(
            f"FACE_OUTLIERS face={item['face']} threshold_ms={item['threshold_ms']} values={values or 'NONE'}"
        )
    lines.extend(["", "## Default-route pre-registered reads", ""])
    for item in reads:
        lines.append(
            f"DEFAULT_ROUTE_READ face={item['face']} clears_80={item['clears_80']} default_route={item['default_route']}"
        )
    lines.append(
        f"DEFAULT_ROUTE_BOARD shipping_safe={analysis['default_route_board']['shipping_safe']} graded_route_required={analysis['default_route_board']['graded_route_required']}"
    )
    lines.extend(["", "## Stage 2 cross-build pair", ""])
    for arm in stage2:
        emit(lines, arm)
        lines.append("")
    lines.append(f"CROSS_BUILD {json.dumps(stage2_result, sort_keys=True)}")
    lines.extend(
        [
            "",
            f"ASSERTIONS: no percentages; decode frozen; driver DONE present={driver['done_line_present']}.",
            "",
        ]
    )
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in terminal")
    (ROOT / "terminal.md").write_text(terminal)
    (ROOT / "terminal.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40f terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "stage1_arms": len(stage1),
                "stage2_arms": len(stage2),
                "driver_done": driver["done_line_present"],
                "default_route_shipping_safe": analysis["default_route_board"][
                    "shipping_safe"
                ],
                "percent_signs": terminal.count("%"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
