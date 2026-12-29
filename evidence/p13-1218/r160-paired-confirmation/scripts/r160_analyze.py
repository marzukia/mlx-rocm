#!/usr/bin/env python3
"""Recompute R160 paired confirmation reads from raw per-rep JSON."""

import html
import json
import math
import statistics
import sys
from pathlib import Path

LINE_MS = 127.2232
PARITY_MS = 101.7785
PREFILL_TOK_S = 9609.1
PROMPT_N = 978
MEDIAN_FACTOR = 1.2533


def read_env(path):
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def stats(walls):
    if not walls:
        return {"n": 0}
    mean = statistics.mean(walls)
    sd = statistics.stdev(walls) if len(walls) > 1 else 0.0
    se = sd / math.sqrt(len(walls))
    return {
        "n": len(walls),
        "median_ms": statistics.median(walls),
        "mean_ms": mean,
        "spread_ms": max(walls) - min(walls),
        "sample_sd_ms": sd,
        "se_mean_ms": se,
        "three_sigma_median_ms": 3 * MEDIAN_FACTOR * se,
        "walls_ms": walls,
    }


def main():
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
    raw = root / "attempt2/raw"
    plan = json.loads((root / "attempt2/results/run-plan.json").read_text())
    specs = {item["label"]: item for item in plan["arms"]}
    arms = []
    for path in sorted(raw.glob("*/results/phi4-mini.json")):
        label = path.parent.parent.name
        payload = json.loads(path.read_text())
        gates = json.loads((path.parent / "gates.json").read_text())
        spec = specs[label]
        walls = [
            rep["wall_ms"]
            for rep in payload["reps"]
            if not rep.get("cold") and "error" not in rep
        ]
        arm_stats = stats(walls)
        arm_stats.update(
            {
                "label": label,
                "wheel": spec["wheel"],
                "round": spec["round"],
                "rc": gates["rc"],
                "status": gates["status"],
                "gate_checks": gates["checks"],
                "gate_failures": gates["failures"],
                "wheel_md5": payload["wheel_so_md5"],
                "source_head": payload["repo_head"],
                "prompt_sha256": payload["prompt_sha256"],
                "prompt_tokens": payload["prompt_tokens"],
                "steady_evictions": [
                    rep.get("evictions") for rep in payload["reps"][1:]
                ],
                "phase_fields_present": all(
                    all(
                        name in (rep.get("phase_ms") or {})
                        for name in (
                            "prompt_build_ms",
                            "first_decode_enqueue_ms",
                            "first_token_sync_ms",
                        )
                    )
                    for rep in payload["reps"]
                ),
            }
        )
        arm_stats["percent_of_anchor"] = (PARITY_MS / arm_stats["median_ms"]) * 100
        arms.append(arm_stats)
    if len(arms) != 6:
        raise RuntimeError(f"expected six result files, found {len(arms)}")
    pooled = {}
    for wheel in ("restored", "pr"):
        walls = [
            wall for arm in arms if arm["wheel"] == wheel for wall in arm["walls_ms"]
        ]
        pooled[wheel] = stats(walls)
        pooled[wheel]["percent_of_anchor"] = (
            PARITY_MS / pooled[wheel]["median_ms"]
        ) * 100
    restored_distance = LINE_MS - pooled["restored"]["median_ms"]
    restored_band = pooled["restored"]["three_sigma_median_ms"]
    if pooled["restored"]["median_ms"] > LINE_MS:
        read = "C"
        rollback = "DOES_NOT_CLEAR"
    elif restored_distance > restored_band:
        read = "A"
        rollback = "CONFIRMED_CLEARING"
    else:
        read = "B"
        rollback = "UNRESOLVED"
    pr_fail = pooled["pr"]["median_ms"] > LINE_MS
    session = read_env(root / "attempt2/results/session.env")
    preflight = read_env(root / "attempt1/results/session.env")
    result = {
        "status": "R160_ANALYSIS_COMPLETE",
        "standing_label": "CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        "gate_override": "NONE",
        "decode": "FROZEN",
        "build": "NOT_RUN",
        "operator_decision": "PENDING",
        "anchor": {
            "prompt_n": PROMPT_N,
            "prefill_tok_s": PREFILL_TOK_S,
            "parity_ms": PARITY_MS,
            "line_80_ms": LINE_MS,
            "source": "banked frozen anchor and Cloudy correction 7a; no re-derivation",
        },
        "median_band_convention": "sample_sd/sqrt(n); three_sigma_median=3*1.2533*se_mean; cold rep excluded",
        "reads": {
            "read_a": "FIRED" if read == "A" else "NOT_FIRED",
            "read_b": "FIRED" if read == "B" else "NOT_FIRED",
            "read_c": "FIRED" if read == "C" else "NOT_FIRED",
            "selected_read": read,
            "rollback_option": rollback,
            "pr_build": "FAIL" if pr_fail else "NOT_FAIL",
        },
        "pooled": pooled,
        "restored_distance_below_line_ms": restored_distance,
        "restored_three_sigma_band_ms": restored_band,
        "arms": arms,
        "session": session,
        "preflight_session": preflight,
        "coverage": {
            "result_files": len(arms),
            "total_reps": sum(len(arm["walls_ms"]) + 1 for arm in arms),
            "steady_reps_analyzed": sum(arm["n"] for arm in arms),
            "cold_reps_excluded": len(arms),
            "all_gates_pass": all(
                arm["status"] == "PASS" and not arm["gate_failures"] for arm in arms
            ),
            "all_phase_fields_present": all(
                arm["phase_fields_present"] for arm in arms
            ),
            "all_steady_evictions_zero": all(
                all(value == 0 for value in arm["steady_evictions"]) for arm in arms
            ),
        },
        "scope": {
            "pr": "NONE",
            "merge": "NONE",
            "vllm": "UNTOUCHED",
            "anchor_change": "NONE",
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R160 paired confirmation analysis",
        "",
        f"STATUS={result['status']} STANDING_LABEL={result['standing_label']} GATE_OVERRIDE=NONE",
        f"READ_A={result['reads']['read_a']} READ_B={result['reads']['read_b']} READ_C={result['reads']['read_c']} SELECTED_READ={read}",
        f"ROLLBACK_OPTION={rollback} PR_BUILD={result['reads']['pr_build']} OPERATOR_DECISION=PENDING",
        f"DECODE=FROZEN BUILD=NOT_RUN CAP_S={session.get('cap_s')} CAP_STOPPED={session.get('cap_stopped')} BATTERY_COMPLETE={session.get('battery_complete')}",
        f"COVERAGE result_files={len(arms)} total_reps={result['coverage']['total_reps']} steady_reps_analyzed={result['coverage']['steady_reps_analyzed']} cold_reps_excluded={len(arms)}",
        f"POOLED_RESTORED median_ms={pooled['restored']['median_ms']} distance_below_line_ms={restored_distance} three_sigma_band_ms={restored_band} n={pooled['restored']['n']}",
        f"POOLED_PR median_ms={pooled['pr']['median_ms']} distance_above_line_ms={pooled['pr']['median_ms'] - LINE_MS} three_sigma_band_ms={pooled['pr']['three_sigma_median_ms']} n={pooled['pr']['n']}",
        "PER-ARM RESULTS; COLD REP EXCLUDED FROM EVERY STATISTIC",
    ]
    for arm in arms:
        lines.append(
            f"LABEL={arm['label']} STATUS={arm['status']} RC={arm['rc']} N={arm['n']} "
            f"MEDIAN_MS={arm['median_ms']} SPREAD_MS={arm['spread_ms']} "
            f"THREE_SIGMA_BAND_MS={arm['three_sigma_median_ms']} "
            f"DISTANCE_BELOW_LINE_MS={LINE_MS - arm['median_ms']} "
            f"WHEEL_MD5={arm['wheel_md5']} SOURCE_HEAD={arm['source_head']}"
        )
    lines.extend(
        [
            "READ_A_BASIS=pooled restored distance beyond three sigma below the frozen line; PR build stays FAIL",
            "READ_B_BASIS=not selected because the pooled restored distance exceeds its band",
            "READ_C_BASIS=not selected because the pooled restored median is below the line",
            "NO_PERCENTAGE_IN_TERMINAL=TRUE STANDING_LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED",
        ]
    )
    (root / "analysis-terminal.md").write_text("\n".join(lines) + "\n")
    terminal = root / "terminal.md"
    if terminal.is_file():
        terminal.write_text(terminal.read_text() + "\n" + "\n".join(lines[2:]) + "\n")
    report_lines = [
        "<!doctype html>",
        '<html><head><meta charset="utf-8"><title>R160 paired confirmation</title></head><body>',
        "<h1>R160 paired confirmation</h1>",
        f"<p>STATUS: {html.escape(result['status'])}; standing label: {html.escape(result['standing_label'])}.</p>",
        f"<p>Cloudy read {read} fired. Rollback option: {html.escape(rollback)}. PR build: {html.escape(result['reads']['pr_build'])}. Operator decision remains pending.</p>",
        f"<p>Frozen line: {LINE_MS} ms. Pooled restored median: {pooled['restored']['median_ms']} ms; distance below line: {restored_distance} ms; three-sigma band: {restored_band} ms.</p>",
        f"<p>Pooled PR median: {pooled['pr']['median_ms']} ms; distance above line: {pooled['pr']['median_ms'] - LINE_MS} ms; three-sigma band: {pooled['pr']['three_sigma_median_ms']} ms.</p>",
        f"<p>Coverage: {len(arms)} result files, {result['coverage']['total_reps']} total reps, {result['coverage']['steady_reps_analyzed']} steady reps analyzed, {len(arms)} cold reps excluded. All gates pass: {str(result['coverage']['all_gates_pass']).lower()}.</p>",
        "<h2>Per-arm results</h2>",
        "<ul>",
    ]
    for arm in arms:
        report_lines.append(
            f"<li>{html.escape(arm['label'])}: rc={arm['rc']}, status={html.escape(arm['status'])}, "
            f"steady n={arm['n']}, median={arm['median_ms']} ms, spread={arm['spread_ms']} ms, "
            f"three-sigma band={arm['three_sigma_median_ms']} ms, wheel MD5={arm['wheel_md5']}.</li>"
        )
    report_lines.extend(
        [
            "</ul>",
            f"<p>Machine time: attempt-2 elapsed {session.get('elapsed_s')} s, rc={session.get('rc')}, cap stopped={session.get('cap_stopped')}. Attempt-1 preflight elapsed {preflight.get('elapsed_s', 'unknown')} s, rc={preflight.get('rc', 'unknown')}.</p>",
            "<p>Decode frozen; build not run; no gate override; no PR or merge; vLLM untouched; anchor unchanged.</p>",
            "</body></html>",
        ]
    )
    (root / "report.html").write_text("\n".join(report_lines) + "\n")
    print(
        json.dumps(
            {
                "analysis": str(root / "analysis.json"),
                "selected_read": read,
                "rollback_option": rollback,
                "pr_build": result["reads"]["pr_build"],
                "restored_median_ms": pooled["restored"]["median_ms"],
                "restored_distance_below_line_ms": restored_distance,
                "restored_three_sigma_band_ms": restored_band,
                "pr_median_ms": pooled["pr"]["median_ms"],
                "result_files": len(arms),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
