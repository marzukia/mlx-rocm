#!/usr/bin/env python3
"""Generate the R248 result and terminal from preserved attempts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def load(attempt):
    return json.loads((ROOT / attempt / "analysis.json").read_text())


def main():
    first = load("attempt1")
    second = load("attempt2")
    third = load("attempt3")
    arm = third["runs"][0]
    full = json.loads((ROOT / "attempt3/A1-control-window-A-phi4-mini/r248-full.json").read_text())
    evaluation = third["read_evaluation"]
    result = [
        "# R248 repetition-protocol result",
        "",
        f"Status: GATE_FAIL. Attempt 3 stopped at A1 on read (e); elapsed {third['session']['elapsed_s']} s. No graded wall was produced.",
        "",
        "## Attempts",
        "",
        f"- Attempt 1: GATE_FAIL after the inherited R245 ROOT path error; elapsed {first['session']['elapsed_s']} s.",
        f"- Attempt 2: GATE_FAIL at A1 after R248-DIGEST-COUNT expected=4 captured=13; elapsed {second['session']['elapsed_s']} s.",
        f"- Attempt 3: A1 probe rc=0 and valid=True; stopped on LOGITS_MOVE:A1; elapsed {third['session']['elapsed_s']} s.",
        "- No arm was re-run to improve a number. The remaining arms were not run.",
        "",
        "## A1 evidence",
        "",
        f"- Arm: {arm['label']}; rc {arm['rc']}; start {arm['start_iso']}; done {arm['end_iso']}.",
        f"- Wheel md5: {arm['wheel_md5']}; driver md5: {arm['driver_md5']}; algorithm ids: {json.dumps(arm['algorithm_ids'])}.",
        f"- Measured median: {arm['median_ms']} ms; spread: {arm['spread_ms']} ms; outlier count: {arm['outlier_count']}.",
        f"- Graded wall: NOT_RUN because read (e) fired; per-repetition logits digest differs from {EXPECTED}.",
        f"- Output-gate logits digest: {full['output_gate']['logits_sha256']}.",
        "",
        "## Per-repetition records",
        "",
    ]
    for rep in full["reps"]:
        result.append(
            f"- rep {rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} "
            f"cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} "
            f"evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} "
            f"logits_sha256={rep.get('logits_sha256')} stream_sha={rep.get('stream_sha')}."
        )
    result += [
        "",
        "## Reads",
        "",
        *[f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}" for label, item in evaluation["reads"].items()],
        "- No percentage published.",
        "",
        "## Provenance",
        "",
        f"- Control wheel md5: {arm['wheel_md5']}.",
        f"- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.",
        f"- Window A driver md5: {arm['driver_md5']}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R248 terminal",
        "",
        f"Session=GATE_FAIL attempt=3 start={third['session']['start_iso']} done={third['session']['done_iso']} elapsed_s={third['session']['elapsed_s']}",
        f"Error={third['error']}",
        "CAUSE=UNNAMED",
        "",
        "## Arm terminal",
        "",
        f"- A1 rc={arm['rc']} start={arm['start_iso']} done={arm['end_iso']} wheel_md5={arm['wheel_md5']} driver_md5={arm['driver_md5']} measured_median_ms={arm['median_ms']} spread_ms={arm['spread_ms']} outlier_count={arm['outlier_count']} algorithm_ids={json.dumps(arm['algorithm_ids'])} graded_wall=NOT_RUN",
        f"- output_gate_logits_sha256={full['output_gate']['logits_sha256']}",
        "",
        "## Per-repetition terminal",
        "",
    ]
    for rep in full["reps"]:
        terminal.append(
            f"- rep={rep.get('rep')} cold={str(rep.get('cold')).lower()} region={rep.get('region')} wall_ms={rep.get('wall_ms')} "
            f"cache_peak={rep.get('cache_peak')} effective_cap={rep.get('effective_cap')} hits={rep.get('hits')} inserts={rep.get('inserts')} "
            f"evictions={rep.get('evictions')} resident_entries={rep.get('resident_entries')} non_cache_active_bytes={rep.get('non_cache_active_bytes')} "
            f"logits_sha256={rep.get('logits_sha256')} stream_sha={rep.get('stream_sha')}"
        )
    terminal += [
        "",
        "## Reads",
        "",
        *[f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}" for label, item in evaluation["reads"].items()],
        "",
        "## Correction record",
        "",
        "- Attempt 1 preserved the inherited ROOT path failure.",
        "- Attempt 2 preserved the logsumexp capture-count failure after a valid probe.",
        "- Attempt 3 preserved the valid A1 probe and the per-repetition logits move; no further arm ran.",
        "",
        "## Provenance",
        "",
        f"- control_wheel_md5={arm['wheel_md5']}",
        "- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d",
        f"- window_a_driver_md5={arm['driver_md5']}",
        "- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(terminal))
    print(json.dumps({"result": str(ROOT / "RESULT.md"), "terminal": str(ROOT / "TERMINAL.md"), "status": third["status"], "read_e": evaluation["reads"]["e"]}, sort_keys=True))


if __name__ == "__main__":
    main()
