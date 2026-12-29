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
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("MLX_ROCM_") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
        if line.startswith("DEFAULT_ROUTE="):
            default_route = line.split("=", 1)[1]
    return {"mlx_env": values, "default_route": default_route}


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


def stage2_summary(arms):
    result = {}
    for prefix in ("pr", "r159"):
        selected = [
            arm for arm in arms if arm["session"].startswith(f"stage2/{prefix}-round")
        ]
        steady_routes = [
            route
            for arm in selected
            for route in arm["route_counters"]
            if not route["cold"]
        ]
        result[prefix] = {
            "arms": [arm["label"] for arm in selected],
            "rc_values": [arm["rc"] for arm in selected],
            "mean_round_median_ms": mean_medians(selected),
            "churn_free": bool(steady_routes)
            and all((route["evictions"] or 0) == 0 for route in steady_routes),
            "valid": bool(selected) and all(arm["valid"] for arm in selected),
        }
    pr = result["pr"]["mean_round_median_ms"]
    r159 = result["r159"]["mean_round_median_ms"]
    reference = 149.4292
    old = 133.6533
    if pr is not None and r159 is not None:
        nearest = "133.6533" if abs(r159 - old) <= abs(r159 - reference) else "149.4292"
        result["cross_build"] = {
            "pr_rerun_mean_ms": pr,
            "r159_mean_ms": r159,
            "pr_reference_mean_ms": reference,
            "old_r159_bank_ms": old,
            "rerun_spread_ms": abs(pr - r159),
            "spread_vs_pr_reference_ms": abs(r159 - reference),
            "nearest_banked_state": nearest,
            "pre_registered_read": (
                "C9_ROLLBACK_PLAN_CANDIDATE"
                if nearest == "133.6533"
                else "OLD_133_STATE_RETIREMENT_CANDIDATE"
            ),
        }
    result["void_control_rerun"] = {
        "status": (
            "RERUN_COMPLETED"
            if result["pr"]["valid"]
            and len(result["pr"]["arms"]) == 2
            and all(rc == 0 for rc in result["pr"]["rc_values"])
            else "RERUN_INCOMPLETE"
        ),
        "required_by": "R40e BOARD_WHEEL_MISMATCH",
    }
    return result


def emit(lines, arm):
    steady = arm["steady"] or {}
    accepted = arm["accepted_stream_class"]
    lines.append(
        f"ARM {arm['label']}: rc={arm['rc']} valid={arm['valid']} steady_n={steady.get('n')} median_ms={steady.get('median_ms')} spread_ms={steady.get('spread_ms')} default_route={arm['default_route']} pin={accepted['regression_label']}"
    )
    lines.append(
        f"ENV {arm['label']}: mlx_env={json.dumps(arm['mlx_env'], sort_keys=True)} default_route={arm['default_route']}"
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


def main():
    session = BASE.read_env(ROOT / "results/session.env")
    build_path = ROOT / "results/r159-build.env"
    build = BASE.read_env(build_path) if build_path.exists() else {}
    stage1 = []
    stage2 = []
    for group in ("stage1/round1", "stage1/round2"):
        for path in sorted((ROOT / group / "results").glob("*.json")):
            stage1.append(make_arm(group, path))
    for group in (
        "stage2/pr-round1",
        "stage2/pr-round2",
        "stage2/r159-round1",
        "stage2/r159-round2",
    ):
        for path in sorted((ROOT / group / "results").glob("*.json")):
            stage2.append(make_arm(group, path))
    reads = default_route_reads(stage1)
    stage2_result = stage2_summary(stage2)
    driver_log = (ROOT / "logs/driver.log").read_text(errors="replace")
    driver = {
        "done_line_present": "R40F-SESSION-DONE" in driver_log,
        "last_line": driver_log.splitlines()[-1] if driver_log.splitlines() else None,
        "mandatory_on_every_exit_path": True,
    }
    analysis = {
        "status": "R40F_TERMINAL_BANKED",
        "session": session,
        "r159_build": build,
        "driver": driver,
        "stage1_arms": stage1,
        "stage2_arms": stage2,
        "default_route_reads": reads,
        "default_route_board": {
            "shipping_safe": all(item["clears_80"] for item in reads),
            "graded_route_required": any(not item["clears_80"] for item in reads),
        },
        "face_relative_outlier_checks": BASE.face_relative_checks({"battery": stage1}),
        "stage2": stage2_result,
        "notes": [
            "No percentage is published in terminal.md.",
            "Decode is FROZEN.",
            "Default-route arms have no MLX_ROCM_R159 variable; stage2 arms have MLX_ROCM_R159=1.",
        ],
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40f default-route and cross-build terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed={session.get('failed')}.",
        f"DRIVER: done_line_present={driver['done_line_present']} last_line={driver['last_line']}.",
        f"BUILD: {json.dumps(build, sort_keys=True)}.",
        "METHOD: one fresh process per face per arm; stage1 has no MLX_ROCM_R159 variable; stage2 has MLX_ROCM_R159=1; decode FROZEN; no percentages in this terminal.",
        "SHIPPING_STATE: STRUCK_DEFAULT_ROUTE_PLUS_TRACE_ON; stage 1 is not factory default.",
        "",
        "## Stage 1 default-route battery",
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
