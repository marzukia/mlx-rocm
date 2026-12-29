#!/usr/bin/env python3
"""Generate the R249 result and terminal from the single preserved attempt."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    analysis = json.loads((ROOT / "attempt1/analysis.json").read_text())
    arm = analysis["runs"][0]
    full = json.loads(
        (ROOT / "attempt1/B2-control-window-A-phi4-mini/r249-full.json").read_text()
    )
    evaluation = analysis["read_evaluation"]
    result = [
        "# R249 graded-protocol result",
        "",
        f"Status: GATE_FAIL. The single attempt stopped at B2 with rc=2 after an HBM-full allocation at rep 8; elapsed {analysis['session']['elapsed_s']} s. No retry and no graded wall were produced.",
        "",
        "## Arm evidence",
        "",
        f"- Arm: {arm['label']}; rc {arm['rc']}; start {arm['start_iso']}; done {arm['end_iso']}.",
        f"- Wheel md5: {arm['wheel_md5']}; driver md5: {arm['driver_md5']}; runner md5: {arm['runner_md5']}; algorithm ids: {json.dumps(arm['algorithm_ids'])}.",
        f"- Median: {arm['median_ms']}; spread: {arm['spread_ms']}; outlier count: {arm['outlier_count']}; phase-closure median: {arm['phase_closure_median_ms']} ms.",
        f"- Death: {json.dumps(arm['death_list'], sort_keys=True)}.",
        f"- Lock: {analysis['lock_path']}; pre-arm occupants and settled free-memory samples are preserved in attempt1/session.log.",
        "",
        "## Per-repetition records",
        "",
    ]
    for rep in full["reps"]:
        phase = rep.get("phase_ms") or {}
        result.append(
            f"- rep {rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} "
            f"prompt_build_ms={phase.get('prompt_build_ms')} first_decode_enqueue_ms={phase.get('first_decode_enqueue_ms')} first_token_sync_ms={phase.get('first_token_sync_ms')} "
            f"closure_residual_ms={rep.get('closure_residual_ms')} cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} "
            f"evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} stream_sha={rep.get('stream_sha')}."
        )
    result += [
        "",
        "## Reads",
        "",
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in evaluation["reads"].items()
        ],
        "- No percentage published.",
        "",
        "## Zero-card and lock record",
        "",
        "- The home directory is 618G; its five largest children are `.cache` 161G, `models` 180G, `hf-qwen38` 81G, `qwen38` 23G, and `phi4-spec` 15G, all lane worktrees/model copies.",
        "- The per-user quota tool was unavailable; the mount report shows no `usrquota` option. The lock was relocated to `/var/tmp/gpu.lock.1` with the same protocol.",
        "- No host state outside the lane paths was changed.",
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
        "# R249 terminal",
        "",
        f"Session=GATE_FAIL attempt=1 start={analysis['session']['start_iso']} done={analysis['session']['done_iso']} elapsed_s={analysis['session']['elapsed_s']} lock={analysis['lock_path']}",
        f"Error={analysis['error']}",
        "CAUSE=UNNAMED",
        "",
        "## Arm terminal",
        "",
        f"- B2 rc={arm['rc']} start={arm['start_iso']} done={arm['end_iso']} wheel_md5={arm['wheel_md5']} driver_md5={arm['driver_md5']} runner_md5={arm['runner_md5']} median_ms={arm['median_ms']} spread_ms={arm['spread_ms']} outlier_count={arm['outlier_count']} algorithm_ids={json.dumps(arm['algorithm_ids'])} phase_closure_median_ms={arm['phase_closure_median_ms']} graded_wall=NOT_RUN",
        f"- death_list={json.dumps(arm['death_list'], sort_keys=True)}",
        "",
        "## Per-repetition terminal",
        "",
    ]
    for rep in full["reps"]:
        phase = rep.get("phase_ms") or {}
        terminal.append(
            f"- rep={rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} "
            f"prompt_build_ms={phase.get('prompt_build_ms')} first_decode_enqueue_ms={phase.get('first_decode_enqueue_ms')} first_token_sync_ms={phase.get('first_token_sync_ms')} "
            f"closure_residual_ms={rep.get('closure_residual_ms')} cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} "
            f"evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} stream_sha={rep.get('stream_sha')}"
        )
    terminal += [
        "",
        "## Reads",
        "",
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in evaluation["reads"].items()
        ],
        "",
        "## Zero-card and lock record",
        "",
        "- Home directory: 618G. Five largest children: .cache 161G, models 180G, hf-qwen38 81G, qwen38 23G, phi4-spec 15G; all are lane worktrees/model copies.",
        "- Per-user quota report: `zsh:1: command not found: quota`; mount report has no `usrquota` option.",
        "- Relocated lock: /var/tmp/gpu.lock.1. Pre-arm occupants and free-memory settled samples are in attempt1/session.log.",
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
                "status": analysis["status"],
                "error": analysis["error"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
