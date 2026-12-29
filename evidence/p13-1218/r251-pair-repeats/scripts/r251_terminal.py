#!/usr/bin/env python3
"""Generate the R251 result and terminal from the preserved single attempt."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def algorithm_ids(text):
    return sorted(set(re.findall(r"\[gemm-decide\].*?\balgo=([0-9a-fA-F]+)", text)))


def phase_summary(phase, log_text):
    walls = [
        value for value in phase.get("walls_ms", []) if isinstance(value, (int, float))
    ]
    within_range = max(walls) - min(walls) if walls else "NOT_RUN"
    return {
        "label": phase.get("label"),
        "status": phase.get("status"),
        "rc": phase.get("rc", "NOT_CAPTURED"),
        "start_iso": phase.get("start_iso"),
        "end_iso": phase.get("end_iso"),
        "wheel_md5": phase.get("control_wheel_md5", phase.get("reference_server_md5")),
        "median_ms": phase.get("median_ms"),
        "within_arm_range_ms": within_range,
        "spread_ms": phase.get("spread_ms"),
        "mad_ms": phase.get("mad_ms"),
        "outlier_count": phase.get("outlier_count"),
        "steady_n": phase.get("n"),
        "algorithm_ids": algorithm_ids(log_text) if log_text else [],
        "death_list": phase.get("death_list", []),
    }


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


def reference_reps(label, driver_text):
    records = []
    for line in driver_text.splitlines():
        if not line.startswith("R242-REF-REP "):
            continue
        fields = {}
        for part in line.split()[1:]:
            if "=" in part:
                key, value = part.split("=", 1)
                fields[key] = value
        if fields.get("phase") != label:
            continue
        records.append(
            {
                "rep": fields.get("rep"),
                "region": "reference",
                "prompt_n": fields.get("prompt_n"),
                "wall_ms": fields.get("prompt_ms"),
                "prompt_build_ms": fields.get("prompt_ms"),
                "first_decode_enqueue_ms": "NOT_AVAILABLE",
                "first_token_sync_ms": "NOT_AVAILABLE",
                "closure_residual_ms": "NOT_AVAILABLE",
                "cache_n": fields.get("cache_n"),
                "http_wall_ms": fields.get("http_wall_ms"),
                "stream_sha": "NOT_AVAILABLE",
            }
        )
    return records


def main():
    analysis = json.loads((ROOT / "attempt1/analysis.json").read_text())
    evaluation = analysis["read_evaluation"]
    driver_text = (ROOT / "attempt1/driver-output.log").read_text(errors="replace")
    phase_by_label = {phase["label"]: phase for phase in analysis["phases"]}
    summaries = []
    for label in ("P1", "G1", "H1", "G2", "H2", "G3", "H3", "P4"):
        if label in phase_by_label:
            log_path = (
                ROOT
                / "attempt1"
                / (
                    f"{label}.log"
                    if label not in ("P1", "P4")
                    else f"{label}-server.log"
                )
            )
            summaries.append(
                phase_summary(
                    phase_by_label[label],
                    log_path.read_text(errors="replace") if log_path.exists() else "",
                )
            )
    margin = evaluation["candidate_margin_ms"]
    three_se = evaluation["three_standard_errors_ms"]
    raw_decision = (
        "PASS"
        if margin > three_se
        else ("FAIL" if margin < -three_se else "UNRESOLVED")
    )
    audit = {
        "raw_three_se_decision": raw_decision,
        "final_decision": evaluation["grade_decision"],
        "candidate_central_estimate_ms": evaluation["candidate_central_estimate_ms"],
        "candidate_standard_error_ms": evaluation["candidate_standard_error_ms"],
        "grade_line_ms": evaluation["grade_line_ms"],
        "candidate_margin_ms": margin,
        "three_standard_errors_ms": three_se,
        "within_arm_range_ms": evaluation["within_arm_range_ms"],
        "controls_in_band": evaluation["reads"]["b"]["condition_met"],
        "bracket_stable": evaluation["bracket_stable"],
        "board_settled": evaluation["board_settled"],
        "scatter_unresolved": evaluation["scatter_unresolved"],
    }
    (ROOT / "decision-audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    result = [
        "# R251 paired repeats result",
        "",
        f"Execution: {analysis['status']}. Final decision: {evaluation['grade_decision']}. Publication: MILLISECONDS_ONLY. The single attempt ran P1, G1, H1, G2, H2, G3, H3 and P4 in {analysis['session']['elapsed_s']} s.",
        "",
        "## Decision audit",
        "",
        f"- Candidate central estimate: {evaluation['candidate_central_estimate_ms']} ms; standard error: {evaluation['candidate_standard_error_ms']} ms; line: {evaluation['grade_line_ms']} ms; margin: {margin} ms; three SE: {three_se} ms.",
        f"- Raw three-SE decision: {raw_decision}. Final decision: {evaluation['grade_decision']}. Within-arm range: {evaluation['within_arm_range_ms']} ms; scatter unresolved: {str(evaluation['scatter_unresolved']).lower()}.",
        f"- Controls: {json.dumps(evaluation['control_medians_ms'])} ms; central estimate {evaluation['control_central_estimate_ms']} ms; SE {evaluation['control_standard_error_ms']} ms. Publishing band: 131.9404-138.8661 ms; controls in band: {str(evaluation['reads']['b']['condition_met']).lower()}.",
        f"- Bracket stable: {str(evaluation['bracket_stable']).lower()}; yardstick delta fraction: {evaluation['yardstick_delta_fraction']}. Board settled: {str(evaluation['board_settled']).lower()}.",
        f"- Derived matched-order paired difference: {evaluation['paired_central_estimate_ms']} ms; SE {evaluation['paired_standard_error_ms']} ms; differences {json.dumps(evaluation['paired_differences_ms'])} ms. This is not the absolute-line grade.",
        f"- Cost of halving the error: {evaluation['cost_of_halving_error']}.",
        "",
        "## Phase evidence",
        "",
    ]
    for item in summaries:
        result.append(
            f"- {item['label']}: status={item['status']} rc={item['rc']} start={item['start_iso']} done={item['end_iso']} wheel_or_server_md5={item['wheel_md5']} median_ms={item['median_ms']} within_arm_range_ms={item['within_arm_range_ms']} spread_ms={item['spread_ms']} mad_ms={item['mad_ms']} steady_n={item['steady_n']} outlier_count={item['outlier_count']} algorithm_ids={json.dumps(item['algorithm_ids'])}."
        )
    result += [
        "",
        "## Provenance and lock",
        "",
        "- Lock: /var/tmp/gpu.lock.1; append succeeded. Cache and temp writers resolved under /var/tmp; opening and settled-memory witnesses are preserved in attempt1/driver-output.log and attempt1/session.log.",
        "- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674. Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d. Window A driver md5: 827fc065c4d507d7549af16a45b98846. Original runner md5: a000331642195c939c6a850417ff4fb9.",
        "- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b. GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. R250 and R250A remain separate session states.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R251 terminal",
        "",
        f"Session={analysis['status']} attempt=1 start={analysis['session']['start_iso']} done={analysis['session']['done_iso']} elapsed_s={analysis['session']['elapsed_s']} lock=/var/tmp/gpu.lock.1",
        f"Error={analysis['error']}",
        "CAUSE=UNNAMED",
        "Publication=MILLISECONDS_ONLY",
        f"Final_decision={evaluation['grade_decision']}",
        f"Raw_three_SE_decision={raw_decision}",
        f"BRACKET_MISSING={str(analysis.get('bracket_missing', False)).lower()}",
        "",
        "## Decision terminal",
        "",
        f"- candidate_central_estimate_ms={evaluation['candidate_central_estimate_ms']} candidate_standard_error_ms={evaluation['candidate_standard_error_ms']} grade_line_ms={evaluation['grade_line_ms']} candidate_margin_ms={margin} three_standard_errors_ms={three_se} within_arm_range_ms={evaluation['within_arm_range_ms']} scatter_unresolved={str(evaluation['scatter_unresolved']).lower()} board_settled={str(evaluation['board_settled']).lower()}.",
        f"- control_medians_ms={json.dumps(evaluation['control_medians_ms'])} control_central_estimate_ms={evaluation['control_central_estimate_ms']} control_standard_error_ms={evaluation['control_standard_error_ms']} controls_in_band={str(evaluation['reads']['b']['condition_met']).lower()}.",
        f"- paired_differences_ms={json.dumps(evaluation['paired_differences_ms'])} paired_central_estimate_ms={evaluation['paired_central_estimate_ms']} paired_standard_error_ms={evaluation['paired_standard_error_ms']} label={evaluation['paired_label']}.",
        f"- cost_of_halving_error={evaluation['cost_of_halving_error']}.",
        "",
        "## Phase terminal",
        "",
    ]
    for item in summaries:
        terminal.append(
            f"- {item['label']}: status={item['status']} rc={item['rc']} start={item['start_iso']} done={item['end_iso']} wheel_or_server_md5={item['wheel_md5']} median_ms={item['median_ms']} within_arm_range_ms={item['within_arm_range_ms']} spread_ms={item['spread_ms']} mad_ms={item['mad_ms']} steady_n={item['steady_n']} outlier_count={item['outlier_count']} algorithm_ids={json.dumps(item['algorithm_ids'])} death_list={json.dumps(item['death_list'])}."
        )
    terminal += ["", "## Per-repetition terminal", ""]
    for label in ("P1", "G1", "H1", "G2", "H2", "G3", "H3", "P4"):
        records = (
            reference_reps(label, driver_text)
            if label in ("P1", "P4")
            else graded_reps(label)
        )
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
                        "prompt_n",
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
                        "cache_n",
                        "http_wall_ms",
                        "stream_sha",
                    )
                    if key in rep
                )
            )
    terminal += [
        "",
        "## Opening and lock witness",
        "",
        "- Lock path: /var/tmp/gpu.lock.1; append succeeded.",
        f"- Cache paths: {json.dumps(analysis.get('cache_paths', {}), sort_keys=True)}",
        "- Pre-arm occupants and ten settled free-memory samples are in attempt1/session.log. No host state outside lane paths was changed.",
        "",
        "## Provenance",
        "",
        "- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674",
        "- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d",
        "- window_a_driver_md5=827fc065c4d507d7549af16a45b98846",
        "- original_runner_md5=a000331642195c939c6a850417ff4fb9",
        "- reference_server_md5=3c1f5c632b780f3ec521526ed8a96f6b",
        "- gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7",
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
                "final_decision": evaluation["grade_decision"],
                "raw_three_se_decision": raw_decision,
                "candidate_central_estimate_ms": evaluation[
                    "candidate_central_estimate_ms"
                ],
                "candidate_standard_error_ms": evaluation[
                    "candidate_standard_error_ms"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
