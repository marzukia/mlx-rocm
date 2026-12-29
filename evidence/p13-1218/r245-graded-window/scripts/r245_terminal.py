#!/usr/bin/env python3
"""Build R245 derived arm logs, terminal, and result summary."""

import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = ROOT / "attempt1"
OUT = ROOT / "arm-logs"
DATA = json.loads((ATTEMPT / "analysis.json").read_text())
RUNS = DATA["runs"]
EVALUATION = DATA["round_evaluation"]


def number(value):
    return f"{value:.6f}" if isinstance(value, (int, float)) else "NOT_RUN"


def boolean(value):
    return str(bool(value)).lower()


def make_arm_log(record):
    label = record["label"]
    window = record["window"]
    raw_lines = (ATTEMPT / f"{label}.log").read_text(errors="replace").splitlines()
    annotated = []
    for line in raw_lines:
        if "wall_ms" in line and "region=" not in line:
            rep_class = ""
            if line.startswith(("R70-REP ", "R115-REP ")):
                try:
                    payload = json.loads(line.split(" ", 1)[1])
                    rep_class = "cold_excluded" if payload.get("rep") == 0 else "steady"
                except (json.JSONDecodeError, IndexError):
                    pass
            line += f" region={window} window={window} round={record['round']}"
            if rep_class:
                line += f" rep_class={rep_class}"
        annotated.append(line)
    reps = record.get("memory", {}).get("per_rep", [])
    cache = reps[-1] if reps else {}
    header = [
        f"R245-ARM-START label={label} round={record['round']} face={record['face']} arm={record['arm']} phase={record['phase']} region={window} window={window} start_iso={record['start_iso']} wheel_md5={record['wheel_md5']} driver_md5={record['driver_md5']} reps={record['memory']['expected_reps']} steady_required={record['steady_n']}",
        f"R245-ARM-STEADY steady_n={record['steady_n']} cold_excluded=1 outlier_count={record['outlier_count']} logits_sha256={record['logits_sha256']} stream_sha={record['stream_sha']}",
        f"R245-CACHE-SUMMARY cache_peak={cache.get('cache_peak')} allocator_cache_after_bytes={cache.get('allocator_cache_after_bytes')} evictions={cache.get('evictions')} resident_entries={cache.get('resident_entries')}",
    ]
    footer = [
        f"R245-ARM-DONE label={label} round={record['round']} end_iso={record['end_iso']} rc={record['rc']} region={window} window={window} wheel_md5={record['wheel_md5']} driver_md5={record['driver_md5']} median_ms={record['median_ms']} spread_ms={record['spread_ms']} steady_n={record['steady_n']} outlier_count={record['outlier_count']} logits_sha256={record['logits_sha256']} stream_sha={record['stream_sha']}",
    ]
    (OUT / f"{label}.log").write_text("\n".join(header + annotated + footer) + "\n")


def make_terminal():
    lines = [
        "# R245 terminal",
        "",
        f"Session={DATA['status']} arms={DATA['actual_arms']}/{DATA['expected_arms']} elapsed_s={DATA['session']['elapsed_s']:.6f} start={DATA['session']['start_iso']} done={DATA['session']['done_iso']}",
        "CAUSE=UNNAMED",
        "",
        "## Round terminal",
        "",
        "| round | control rc | control median ms | control SEM ms | candidate rc | candidate median ms | delta ms | closing rc | closing median ms | closing agreement | graded | wall quote |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for item in EVALUATION["rounds"]:
        lines.append(
            f"| {item['round']} | {item['control_rc']} | {number(item['control_median_ms'])} | {number(item['control_sem_ms'])} | {item['candidate_rc']} | {number(item['candidate_median_ms'])} | {number(item['candidate_minus_control_delta_ms'])} | {item['closing_rc']} | {number(item['closing_control_median_ms'])} | {boolean(item['closing_agreement_within_2_percent'])} | {boolean(item['graded'])} | {'UNQUOTED_INSTRUMENT_FINDING' if EVALUATION['reads']['c']['rounds_disagree'] else item['wall_quote_status']} |"
        )
    lines += [
        "",
        "## Arm result index",
        "",
        "| order | arm | round | rc | result | median ms | steady n | outliers |",
        "|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for record in RUNS:
        lines.append(
            f"| {record['order_index']} | {record['label']} | {record['round']} | {record['rc']} | attempt1/results/{record['label']}.json | {number(record['median_ms'])} | {record['steady_n']} | {record['outlier_count']} |"
        )
    lines += [
        "",
        "## Cross-round control shifts",
        "",
        "| rounds | control delta ms | SEM sum ms | overlap |",
        "|---|---:|---:|---|",
    ]
    summaries = EVALUATION["rounds"]
    for left, right in combinations(summaries, 2):
        delta = abs(left["control_median_ms"] - right["control_median_ms"])
        sem_sum = left["control_sem_ms"] + right["control_sem_ms"]
        lines.append(
            f"| {left['round']}-{right['round']} | {delta:.6f} | {sem_sum:.6f} | {boolean(delta <= sem_sum)} |"
        )
    lines += [
        "",
        f"Graded round: {EVALUATION['graded_round'] or 'NONE'}; rounds disagree: {boolean(EVALUATION['reads']['c']['rounds_disagree'])}; wall assignment: CLOUDY.",
        "",
        "Raw probe logs and enriched results are under attempt1/. Derived arm logs are under arm-logs/.",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(lines))


def make_result():
    session = DATA["session"]
    lines = [
        "# R245 graded-window result",
        "",
        f"Status: {DATA['status']}. Board complete: {boolean(DATA['board_complete'])}. Executed arms: {DATA['actual_arms']} of {DATA['expected_arms']}. Elapsed: {session['elapsed_s']:.6f} seconds. Start: {session['start_iso']}; done: {session['done_iso']}.",
        "",
        "No build and no reference-engine run occurred. Decode is frozen, anchors are unchanged, vLLM is untouched, and PR state is unchanged. The cause line is `CAUSE=UNNAMED`.",
        "",
        "## Round results",
        "",
    ]
    for item in EVALUATION["rounds"]:
        lines.append(
            f"- Round {item['round']}: control {number(item['control_median_ms'])} ms; candidate {number(item['candidate_median_ms'])} ms; delta {number(item['candidate_minus_control_delta_ms'])} ms; closing control {number(item['closing_control_median_ms'])} ms; control SEM {number(item['control_sem_ms'])} ms; graded {boolean(item['graded'])}; wall quote {'UNQUOTED_INSTRUMENT_FINDING' if EVALUATION['reads']['c']['rounds_disagree'] else item['wall_quote_status']}."
        )
    reads = EVALUATION["reads"]
    lines += [
        "",
        "## Pre-registered reads",
        "",
        f"- (a) {boolean(reads['a']['condition_met'])}; graded round: {reads['a']['graded_round'] or 'NONE'}.",
        f"- (b) {boolean(reads['b']['condition_met'])}; all control slow: {boolean(reads['b']['all_control_slow'])}; shifts overlap: {boolean(reads['b']['round_shifts_overlap'])}.",
        f"- (c) {boolean(reads['c']['condition_met'])}; rounds disagree: {boolean(reads['c']['rounds_disagree'])}; instrument finding.",
        f"- (d) {boolean(reads['d']['condition_met'])}; output move: {boolean(reads['d']['output_move'])}.",
        f"- (e) {boolean(reads['e']['condition_met'])}; death or failure: {boolean(reads['e']['death_or_failure'])}.",
        "- Control-ratio corrected estimate: NOT_PRESENT because read (b) is not met.",
        "",
        "## Executed order",
        "",
        "EXECUTED_ARM_ORDER=" + json.dumps(session["executed_arm_order"]),
        "",
        "Raw per-repetition walls, cache counters, device snapshots, driver MD5s, identities, and enriched per-arm JSON are under `attempt1/`. Derived arm logs are under `arm-logs/`.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(lines))


OUT.mkdir(exist_ok=True)
for record in RUNS:
    make_arm_log(record)
make_terminal()
make_result()
print(
    json.dumps(
        {
            "arm_logs": len(RUNS),
            "terminal": str(ROOT / "TERMINAL.md"),
            "result": str(ROOT / "RESULT.md"),
        },
        sort_keys=True,
    )
)
