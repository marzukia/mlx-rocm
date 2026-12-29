#!/usr/bin/env python3
"""Generate the R252 environment-state terminal from the preserved attempt."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def algorithm_ids(text):
    return sorted(set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text)))


def graded_reps(label):
    path = ROOT / "attempt1" / f"{label}.log"
    records = []
    if not path.exists():
        return records
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("R70-REP "):
            continue
        try:
            item = json.loads(line.split("R70-REP ", 1)[1])
        except json.JSONDecodeError:
            continue
        phase = item.get("phase_ms") or {}
        wall = item.get("wall_ms")
        closure = None
        if isinstance(wall, (int, float)) and all(
            isinstance(phase.get(key), (int, float))
            for key in (
                "prompt_build_ms",
                "first_decode_enqueue_ms",
                "first_token_sync_ms",
            )
        ):
            closure = (
                wall
                - phase["prompt_build_ms"]
                - phase["first_decode_enqueue_ms"]
                - phase["first_token_sync_ms"]
            )
        records.append(
            {
                "rep": item.get("rep"),
                "cold": item.get("rep") == 0,
                "region": "A",
                "wall_ms": wall,
                "prompt_build_ms": phase.get("prompt_build_ms"),
                "first_decode_enqueue_ms": phase.get("first_decode_enqueue_ms"),
                "first_token_sync_ms": phase.get("first_token_sync_ms"),
                "closure_residual_ms": closure,
                "cache_peak": item.get("cache_peak"),
                "effective_cap": item.get("effective_cap"),
                "hits": item.get("hits"),
                "inserts": item.get("inserts"),
                "evictions": item.get("evictions"),
                "resident_entries": item.get("resident_entries"),
                "non_cache_active_bytes": item.get("non_cache_active_bytes"),
                "stream_sha": item.get("stream_sha"),
            }
        )
    return records


def main():
    analysis = json.loads((ROOT / "attempt1/analysis.json").read_text())
    evaluation = analysis["read_evaluation"]
    correction = json.loads((ROOT / "attempt1/evaluator-correction.json").read_text())
    summaries = []
    for phase in analysis["phases"]:
        label = phase["label"]
        log_path = ROOT / "attempt1" / f"{label}.log"
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        walls = [
            value
            for value in phase.get("walls_ms", [])
            if isinstance(value, (int, float))
        ]
        summaries.append(
            {
                "label": label,
                "status": phase.get("status"),
                "rc": phase.get("rc"),
                "start_iso": phase.get("start_iso"),
                "end_iso": phase.get("end_iso"),
                "wheel_md5": phase.get("control_wheel_md5"),
                "median_ms": phase.get("median_ms"),
                "within_arm_range_ms": max(walls) - min(walls) if walls else "NOT_RUN",
                "spread_ms": phase.get("spread_ms"),
                "mad_ms": phase.get("mad_ms"),
                "steady_n": phase.get("n"),
                "outlier_count": phase.get("outlier_count"),
                "algorithm_ids": algorithm_ids(text),
                "death_list": phase.get("death_list", []),
            }
        )
    result = [
        "# R252 environment-state control result",
        "",
        f"Execution: {analysis['status']}. Final decision: {evaluation['final_decision']}. Publication: {evaluation['publication']}. The single attempt ran E1, E2, E3 and E1b in {analysis['session']['elapsed_s']} s.",
        "",
        "## Instrument-state reads",
        "",
        f"- E1 control redirect OFF: {evaluation['E1_median_ms']} ms; SE {evaluation['E1_standard_error_ms']} ms. E2 control redirect ON: {evaluation['E2_median_ms']} ms; SE {evaluation['E2_standard_error_ms']} ms. Absolute difference {evaluation['E1_E2_absolute_difference_ms']} ms; relative difference {evaluation['E1_E2_relative_difference']}.",
        f"- Read (a): {str(evaluation['reads']['a']['condition_met']).lower()}, outcome {evaluation['reads']['a']['outcome']}. Read (b): {str(evaluation['reads']['b']['condition_met']).lower()}, outcome {evaluation['reads']['b']['outcome']}. Read (c): {str(evaluation['reads']['c']['condition_met']).lower()}, outcome {evaluation['reads']['c']['outcome']}.",
        f"- E1b repeat: {evaluation['E1b_median_ms']} ms; SE {evaluation['E1b_standard_error_ms']} ms. E1 versus E1b difference {evaluation['E1_E1b_absolute_difference_ms']} ms; published scatter {evaluation['published_scatter_ms']} ms.",
        f"- Controls in band: {str(evaluation['controls_in_band']).lower()}; publishing band 131.9404-138.8661 ms. Grade eligible: {str(evaluation['grade_eligible']).lower()}.",
        f"- E3 candidate redirect OFF: {evaluation['E3_median_ms']} ms; SE {evaluation['E3_standard_error_ms']} ms; line {evaluation['grade_line_ms']} ms; margin {evaluation['E3_margin_ms']} ms; three SE {evaluation['E3_three_standard_errors_ms']} ms; raw decision {evaluation['E3_raw_decision']}; final decision {evaluation['final_decision']}.",
        f"- E3 minus E1 paired difference: {evaluation['E3_minus_E1_paired_difference_ms']} ms; protocol {evaluation['paired_protocol']}.",
        f"- Evaluator correction: original publication {correction['original_publication']} changed to {correction['corrected_publication']} because controls are outside the publishing band. The original and corrected evaluations are both preserved.",
        "",
        "## Phase evidence",
        "",
    ]
    for item in summaries:
        result.append(
            f"- {item['label']}: status={item['status']} rc={item['rc']} start={item['start_iso']} done={item['end_iso']} wheel_md5={item['wheel_md5']} median_ms={item['median_ms']} within_arm_range_ms={item['within_arm_range_ms']} spread_ms={item['spread_ms']} mad_ms={item['mad_ms']} steady_n={item['steady_n']} outlier_count={item['outlier_count']} algorithm_ids={json.dumps(item['algorithm_ids'])}."
        )
    result += [
        "",
        "## Provenance and lock",
        "",
        "- Lock: /var/tmp/gpu.lock.1; append succeeded for every phase. Per-phase resolved environment diffs, occupants and settled-memory samples are preserved in attempt1/driver-output.log and attempt1/session.log.",
        "- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674. Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d. Window A driver md5: 827fc065c4d507d7549af16a45b98846. Original runner md5: a000331642195c939c6a850417ff4fb9.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. R250, R250A and R251 remain separate session states.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R252 terminal",
        "",
        f"Session={analysis['status']} attempt=1 start={analysis['session']['start_iso']} done={analysis['session']['done_iso']} elapsed_s={analysis['session']['elapsed_s']} lock=/var/tmp/gpu.lock.1",
        f"Error={analysis['error']}",
        "CAUSE=UNNAMED",
        f"Publication={evaluation['publication']}",
        f"Final_decision={evaluation['final_decision']}",
        f"Raw_E3_decision={evaluation['E3_raw_decision']}",
        "Exit_code_capture=PRESENT",
        "",
        "## Decision terminal",
        "",
        f"- E1_median_ms={evaluation['E1_median_ms']} E1_SE_ms={evaluation['E1_standard_error_ms']} E2_median_ms={evaluation['E2_median_ms']} E2_SE_ms={evaluation['E2_standard_error_ms']} E1_E2_difference_ms={evaluation['E1_E2_absolute_difference_ms']} E1_E2_relative_difference={evaluation['E1_E2_relative_difference']}.",
        f"- E1b_median_ms={evaluation['E1b_median_ms']} E1b_SE_ms={evaluation['E1b_standard_error_ms']} E1_E1b_difference_ms={evaluation['E1_E1b_absolute_difference_ms']} published_scatter_ms={evaluation['published_scatter_ms']} controls_in_band={str(evaluation['controls_in_band']).lower()} grade_eligible={str(evaluation['grade_eligible']).lower()}.",
        f"- E3_median_ms={evaluation['E3_median_ms']} E3_SE_ms={evaluation['E3_standard_error_ms']} grade_line_ms={evaluation['grade_line_ms']} E3_margin_ms={evaluation['E3_margin_ms']} E3_three_SE_ms={evaluation['E3_three_standard_errors_ms']} raw_decision={evaluation['E3_raw_decision']} final_decision={evaluation['final_decision']}.",
        f"- E3_minus_E1_paired_difference_ms={evaluation['E3_minus_E1_paired_difference_ms']} protocol={evaluation['paired_protocol']}.",
        f"- evaluator_correction={json.dumps(correction, sort_keys=True)}",
        "",
        "## Phase terminal",
        "",
    ]
    for item in summaries:
        terminal.append(
            f"- {item['label']}: status={item['status']} rc={item['rc']} start={item['start_iso']} done={item['end_iso']} wheel_md5={item['wheel_md5']} median_ms={item['median_ms']} within_arm_range_ms={item['within_arm_range_ms']} spread_ms={item['spread_ms']} mad_ms={item['mad_ms']} steady_n={item['steady_n']} outlier_count={item['outlier_count']} algorithm_ids={json.dumps(item['algorithm_ids'])} death_list={json.dumps(item['death_list'])}."
        )
    terminal += ["", "## Environment and repetition terminal", ""]
    for label in ("E1", "E2", "E3", "E1b"):
        terminal.append(
            f"- phase={label} environment_diff={json.dumps(analysis.get('environment_diffs', {}).get(label, {}), sort_keys=True)}"
        )
        records = graded_reps(label)
        terminal.append(f"- phase={label} records={len(records)}")
        for rep in records:
            terminal.append(
                "- "
                + " ".join(
                    f"{key}={rep.get(key)}"
                    for key in (
                        "rep",
                        "cold",
                        "region",
                        "wall_ms",
                        "prompt_build_ms",
                        "first_decode_enqueue_ms",
                        "first_token_sync_ms",
                        "closure_residual_ms",
                        "cache_peak",
                        "effective_cap",
                        "hits",
                        "inserts",
                        "evictions",
                        "resident_entries",
                        "non_cache_active_bytes",
                        "stream_sha",
                    )
                )
            )
    terminal += [
        "",
        "## Opening and lock witness",
        "",
        "- Lock path: /var/tmp/gpu.lock.1; append succeeded for every phase. Pre-arm occupants and ten settled free-memory samples per phase are in attempt1/session.log. No host state outside lane paths was changed.",
        "",
        "## Provenance",
        "",
        "- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674",
        "- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d",
        "- window_a_driver_md5=827fc065c4d507d7549af16a45b98846",
        "- original_runner_md5=a000331642195c939c6a850417ff4fb9",
        "- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(terminal))
    print(
        json.dumps(
            {
                "result": str(ROOT / "RESULT.md"),
                "terminal": str(ROOT / "TERMINAL.md"),
                "execution": analysis["status"],
                "final_decision": evaluation["final_decision"],
                "publication": evaluation["publication"],
                "E3_median_ms": evaluation["E3_median_ms"],
                "E3_standard_error_ms": evaluation["E3_standard_error_ms"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
