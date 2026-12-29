#!/usr/bin/env python3
"""Generate the final R248 capture proof, gate audit, result, and terminal."""

import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def load(attempt):
    return json.loads((ROOT / attempt / "analysis.json").read_text())


def md5_file(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    first = load("attempt1")
    second = load("attempt2")
    third = load("attempt3")
    corrected = load("corrected-round-1")
    arm = corrected["runs"][0]
    full = json.loads(
        (
            ROOT / "corrected-round-1/A1-control-window-A-phi4-mini/r248-full.json"
        ).read_text()
    )
    evaluation = corrected["read_evaluation"]
    original_runner = Path(
        "/var/tmp/r244-bank/evidence/p13-1218/r245-graded-window/scripts/prompt_override_runner.py"
    )
    new_runner = ROOT / "scripts/r248_runner.py"
    diff = "\n".join(
        difflib.unified_diff(
            original_runner.read_text().splitlines(),
            new_runner.read_text().splitlines(),
            fromfile="prompt_override_runner.py",
            tofile="r248_runner.py",
            lineterm="",
        )
    )
    original_probe = Path(
        "/var/tmp/r244-bank/evidence/p13-1218/r245-graded-window/scripts/r115_probe.py"
    )
    copied_probe = ROOT / "scripts/r115_probe.py"
    probe_text = copied_probe.read_text()
    start = probe_text.index("def timed_identity_run")
    end = probe_text.index("\ndef main():", start)
    timed_sha = hashlib.sha256(probe_text[start:end].encode()).hexdigest()
    assert original_probe.read_bytes() == copied_probe.read_bytes()
    capture_doc = [
        "# Capture-only proof",
        "",
        f"- Probe md5: {md5_file(copied_probe)}; banked and copied probe bytes are identical.",
        f"- Timed function sha256: {timed_sha}; the timed function text is unchanged.",
        "- Wall-line format: UNCHANGED. The original R70-REP prefix and fields are retained; R248-REP and R248-CAPTURED-DIGEST are added records.",
        "- Control library md5: 637ff91e27b1ed966bec41335bd6e674.",
        "- Candidate library md5: 2c9dfd4e5611b5defd39e3d745d4c95d.",
        "- Window-A driver md5: 827fc065c4d507d7549af16a45b98846.",
        "- Changes are confined to runner capture/finalization and driver parsing; no timed-region code or wall-line format changed.",
        "",
        "```diff",
        diff,
        "```",
        "",
    ]
    (ROOT / "CAPTURE-ONLY.md").write_text("\n".join(capture_doc))
    attempt2_log = (ROOT / "attempt2/A1-control-window-A-phi4-mini.log").read_text(
        errors="replace"
    )
    attempt2_full = json.loads(
        (ROOT / "attempt2/A1-control-window-A-phi4-mini/r248-full.json").read_text()
    )
    rep_lines = {}
    count_line = None
    for lineno, line in enumerate(attempt2_log.splitlines(), 1):
        if line.startswith("R248-REP "):
            payload = json.loads(line.split(" ", 1)[1])
            rep_lines[payload.get("rep")] = lineno
        if line.startswith("R248-DIGEST-COUNT "):
            count_line = lineno
    captured = []
    for index in range(13):
        if index < len(attempt2_full["reps"]):
            captured.append(
                {
                    "index": index,
                    "logits_sha256": attempt2_full["reps"][index].get("logits_sha256"),
                    "log_line": rep_lines.get(index),
                    "serialized": True,
                }
            )
        else:
            captured.append(
                {
                    "index": index,
                    "logits_sha256": "NOT_SERIALIZED",
                    "log_line": count_line,
                    "serialized": False,
                }
            )
    planted = json.loads(
        (ROOT / "dry-run-only/corrected/planted-bad-case.json").read_text()
    )
    audit = {
        "attempt2": {
            "expected_from_observed_log": 4,
            "captured_count": 13,
            "pass": False,
            "captured_digests": captured,
        },
        "corrected": arm["digest_gate"],
        "planted_bad_case": planted,
    }
    (ROOT / "capture-audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    gate_doc = [
        "# Digest gate audit",
        "",
        "- Brief digest-count gate: NONE.",
        "- Attempt 2 observed log: expected_from_observed_log=4; captured_count=13; pass=false.",
        "- Attempt 2 did not serialize the captured list. `capture-audit.json` names all 13 source positions; indices 0-3 contain preserved digests and indices 4-12 are marked NOT_SERIALIZED rather than invented.",
        f"- Corrected gate: expected_from_observed_log={arm['digest_gate']['expected_from_observed_log']}; captured_count={arm['digest_gate']['captured_count']}; pass={str(arm['digest_gate']['pass']).lower()}.",
        f"- Planted bad case: expected_from_observed_log={planted['gate']['expected_from_observed_log']}; captured_count={planted['gate']['captured_count']}; pass={str(planted['gate']['pass']).lower()}; resolved_commands={len(planted['resolved_commands'])}.",
        "",
    ]
    (ROOT / "GATE-AUDIT.md").write_text("\n".join(gate_doc))
    result = [
        "# R248 repetition-protocol result",
        "",
        f"Status: GATE_FAIL. The authorised corrected round stopped at A1 on read (e); elapsed {corrected['session']['elapsed_s']} s. No graded wall was produced and no attempt 4 was run.",
        "",
        "## Attempts",
        "",
        f"- Attempt 1: GATE_FAIL after the inherited R245 ROOT path error; elapsed {first['session']['elapsed_s']} s. Attempts 1 and 2 were banked and pushed at 3fbf6dc2bc8d9339e1ebd7efcfea860db8c23e7f.",
        f"- Attempt 2: GATE_FAIL at A1 after R248-DIGEST-COUNT expected=4 captured=13; elapsed {second['session']['elapsed_s']} s.",
        f"- Attempt 3: pre-ruling GATE_FAIL on LOGITS_MOVE:A1; elapsed {third['session']['elapsed_s']} s.",
        f"- Corrected round 1: A1 probe rc=0 and valid=True; digest gate passed; stopped on LOGITS_MOVE:A1; elapsed {corrected['session']['elapsed_s']} s.",
        "- No arm was re-run to improve a number. The remaining arms were not run.",
        "",
        "## Corrected A1 evidence",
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
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in evaluation["reads"].items()
        ],
        "- No percentage published.",
        "",
        "## Provenance",
        "",
        f"- Control wheel md5: {arm['wheel_md5']}.",
        "- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.",
        f"- Window A driver md5: {arm['driver_md5']}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R248 terminal",
        "",
        f"Session=GATE_FAIL corrected_round=1 start={corrected['session']['start_iso']} done={corrected['session']['done_iso']} elapsed_s={corrected['session']['elapsed_s']}",
        f"Error={corrected['error']}",
        "CAUSE=UNNAMED",
        "",
        "## Arm terminal",
        "",
        f"- A1 rc={arm['rc']} start={arm['start_iso']} done={arm['end_iso']} wheel_md5={arm['wheel_md5']} driver_md5={arm['driver_md5']} measured_median_ms={arm['median_ms']} spread_ms={arm['spread_ms']} outlier_count={arm['outlier_count']} algorithm_ids={json.dumps(arm['algorithm_ids'])} graded_wall=NOT_RUN",
        f"- output_gate_logits_sha256={full['output_gate']['logits_sha256']}",
        f"- digest_gate_expected={arm['digest_gate']['expected_from_observed_log']} digest_gate_captured={arm['digest_gate']['captured_count']} digest_gate_pass={str(arm['digest_gate']['pass']).lower()}",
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
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in evaluation["reads"].items()
        ],
        "",
        "## Correction record",
        "",
        "- Attempt 1 preserved the inherited ROOT path failure and is void-as-executed on provenance.",
        "- Attempt 2 preserved the capture-count failure after a valid probe; its 13 source positions are audited in capture-audit.json.",
        "- Attempt 3 is pre-ruling evidence and is not averaged with the authorised corrected session.",
        "- Corrected round 1 passed the observational digest gate and stopped on read (e); no attempt 4 ran.",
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
    print(
        json.dumps(
            {
                "result": str(ROOT / "RESULT.md"),
                "terminal": str(ROOT / "TERMINAL.md"),
                "capture_doc": str(ROOT / "CAPTURE-ONLY.md"),
                "gate_audit": str(ROOT / "GATE-AUDIT.md"),
                "status": corrected["status"],
                "read_e": evaluation["reads"]["e"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
