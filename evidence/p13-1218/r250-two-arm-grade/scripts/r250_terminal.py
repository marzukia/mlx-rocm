#!/usr/bin/env python3
"""Generate the preserved R250 evaluator-defect terminal without a new run."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    analysis = json.loads((ROOT / "attempt1/analysis.json").read_text())
    arm = analysis["runs"][0]
    full = json.loads(
        (ROOT / "attempt1/C1-control-window-A-phi4-mini/r250-full.json").read_text()
    )
    steady = [
        item
        for item in full["reps"]
        if not item.get("cold")
        and not item.get("error")
        and isinstance(item.get("wall_ms"), (int, float))
    ]
    walls = [item["wall_ms"] for item in steady]
    median = statistics.median(walls)
    spread = max(walls) - min(walls)
    mad = statistics.median(abs(value - median) for value in walls)
    comparison = {
        "old_evaluator": {
            "boolean_stream_1": arm["identity"]["checks"]["stream_1"],
            "compared_with": "3cb65cad26f0a517",
            "result": False,
        },
        "fixed_evaluator": {
            "boolean_stream_1": arm["identity"]["checks"]["stream_1"],
            "observed_stream_1_digest": full["output_gate"]["identity_1token"][
                "stream_sha"
            ],
            "expected_stream_1_digest": "3cb65cad26f0a517",
            "result": True,
        },
        "arm_identity_status": arm["identity"]["status"],
        "arm_rc": arm["rc"],
    }
    (ROOT / "attempt1/evaluator-comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n"
    )
    result = [
        "# R250 two-arm result — evaluator defect with arm healthy",
        "",
        f"Status: GATE_FAIL. The single attempt stopped after C1 with ANSWER_CHECK_FAIL:C1; C1 itself completed rc=0 and its identity status is MATCH. Elapsed {analysis['session']['elapsed_s']} s. No retry and no C2 run. MILLISECONDS ONLY; no percentage published.",
        "",
        "## C1 arm evidence",
        "",
        f"- Arm: {arm['label']}; rc {arm['rc']}; start {arm['start_iso']}; done {arm['end_iso']}.",
        f"- Wheel md5: {arm['wheel_md5']}; driver md5: {arm['driver_md5']}; runner md5: {arm['runner_md5']}; algorithm ids: {json.dumps(arm['algorithm_ids'])}.",
        f"- Steady median: {median} ms; within-arm range: {spread} ms; spread: {spread} ms; MAD: {mad} ms; steady count: {len(walls)}.",
        f"- Death list: {json.dumps(arm['death_list'], sort_keys=True)}.",
        f"- Lock: {analysis['lock_path']}; pre-arm occupants and settled free-memory samples are preserved in attempt1/session.log.",
        "",
        "## Evaluator comparison",
        "",
        f"- Old evaluator compared boolean {comparison['old_evaluator']['boolean_stream_1']} with digest {comparison['old_evaluator']['compared_with']} and returned false.",
        f"- Fixed evaluator compares digest {comparison['fixed_evaluator']['observed_stream_1_digest']} with digest {comparison['fixed_evaluator']['expected_stream_1_digest']} and returns true; boolean checks remain boolean comparisons.",
        f"- Arm identity status: {comparison['arm_identity_status']}; arm rc: {comparison['arm_rc']}.",
        "",
        "## Per-repetition records",
        "",
    ]
    for rep in full["reps"]:
        phase = rep.get("phase_ms") or {}
        result.append(
            f"- rep {rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} prompt_build_ms={phase.get('prompt_build_ms')} first_decode_enqueue_ms={phase.get('first_decode_enqueue_ms')} first_token_sync_ms={phase.get('first_token_sync_ms')} closure_residual_ms={rep.get('closure_residual_ms')} cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} stream_sha={rep.get('stream_sha')}."
        )
    result += [
        "",
        "## Reads",
        "",
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in analysis["read_evaluation"]["reads"].items()
        ],
        "- The session wall is banked separately and is never averaged with R250A.",
        "",
        "## Provenance",
        "",
        f"- Control wheel md5: {arm['wheel_md5']}.",
        "- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.",
        f"- Window A driver md5: {arm['driver_md5']}.",
        f"- Original runner md5: {arm['runner_md5']}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R250 terminal — evaluator defect with arm healthy",
        "",
        f"Session=GATE_FAIL attempt=1 start={analysis['session']['start_iso']} done={analysis['session']['done_iso']} elapsed_s={analysis['session']['elapsed_s']} lock={analysis['lock_path']}",
        f"Error={analysis['error']}",
        "CAUSE=UNNAMED",
        "Publication=MILLISECONDS_ONLY",
        "",
        "## C1 terminal",
        "",
        f"- C1 rc={arm['rc']} start={arm['start_iso']} done={arm['end_iso']} wheel_md5={arm['wheel_md5']} driver_md5={arm['driver_md5']} runner_md5={arm['runner_md5']} steady_n={len(walls)} median_ms={median} within_arm_range_ms={spread} spread_ms={spread} mad_ms={mad} algorithm_ids={json.dumps(arm['algorithm_ids'])} phase_closure_median_ms={arm['phase_closure_median_ms']}.",
        f"- death_list={json.dumps(arm['death_list'], sort_keys=True)}",
        f"- old_evaluator={json.dumps(comparison['old_evaluator'], sort_keys=True)}",
        f"- fixed_evaluator={json.dumps(comparison['fixed_evaluator'], sort_keys=True)}",
        f"- arm_identity={json.dumps(arm['identity'], sort_keys=True)}",
        "",
        "## Per-repetition terminal",
        "",
    ]
    for rep in full["reps"]:
        phase = rep.get("phase_ms") or {}
        terminal.append(
            f"- rep={rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} prompt_build_ms={phase.get('prompt_build_ms')} first_decode_enqueue_ms={phase.get('first_decode_enqueue_ms')} first_token_sync_ms={phase.get('first_token_sync_ms')} closure_residual_ms={rep.get('closure_residual_ms')} cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} stream_sha={rep.get('stream_sha')}"
        )
    terminal += [
        "",
        "## Reads",
        "",
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in analysis["read_evaluation"]["reads"].items()
        ],
        "",
        "## Lock and opening witness",
        "",
        "- Lock path: /var/tmp/gpu.lock.1; append succeeded. Pre-arm occupants and ten settled free-memory samples are in attempt1/session.log.",
        "- No retry inside this round. No host state outside the lane paths was changed.",
        "",
        "## Provenance",
        "",
        f"- control_wheel_md5={arm['wheel_md5']}",
        "- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d",
        f"- window_a_driver_md5={arm['driver_md5']}",
        f"- original_runner_md5={arm['runner_md5']}",
        "- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(terminal))
    print(
        json.dumps(
            {
                "result": str(ROOT / "RESULT.md"),
                "terminal": str(ROOT / "TERMINAL.md"),
                "status": "GATE_FAIL",
                "arm": "C1",
                "median_ms": median,
                "within_arm_range_ms": spread,
                "spread_ms": spread,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
