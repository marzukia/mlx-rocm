#!/usr/bin/env python3
"""Generate the R246 result and terminal from preserved phase JSON."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(attempt):
    return json.loads((ROOT / attempt / "analysis.json").read_text())


def phase_line(phase, run_plan):
    our_warmups = (
        run_plan.get("our_warmups_discarded", "NOT_RUN")
        if phase["label"] == "O"
        else "NOT_RUN"
    )
    prompt_n = (
        run_plan.get("prompt_n", "NOT_RUN") if phase["label"] == "O" else "NOT_RUN"
    )
    return (
        f"- {phase['label']}: {phase['status']}; median {phase.get('median_ms')} ms; "
        f"spread {phase.get('spread_ms')} ms; n {phase.get('n', 'NOT_RUN')}; "
        f"warmups {phase.get('warmups_discarded', our_warmups)}; "
        f"prompt_n {phase.get('prompt_n', prompt_n)}; elapsed {phase.get('elapsed_s')} s."
    )


def main():
    first = load("attempt1")
    second = load("attempt2")
    first_session = first["session"]
    second_session = second["session"]
    first_phases = {item["label"]: item for item in first.get("phases", [])}
    second_phases = second["phases"]
    second_run_plan = json.loads((ROOT / "attempt2" / "run-plan.json").read_text())
    reads = second["read_evaluation"]["reads"]
    result = [
        "# R246 yardstick result",
        "",
        f"Status: COMPLETE on correction attempt 2. Attempt 1: GATE_FAIL at O. Attempt 2 executed R1, O, R2 in {second_session['elapsed_s']} seconds.",
        "",
        "## Attempt 2 phases",
        "",
        *[phase_line(item, second_run_plan) for item in second_phases],
        "",
        "## Pre-registered reads",
        "",
        *[
            f"- ({label}) {str(item['condition_met']).lower()}; {item['outcome']}."
            for label, item in reads.items()
        ],
        f"- Defect verdict: {second['read_evaluation']['defect_verdict']}.",
        "- No percentage published.",
        "",
        "## Attempt 1",
        "",
        f"- Status GATE_FAIL; first failed phase O; elapsed {first_session['elapsed_s']} s; executed order {json.dumps(first_session['executed_phase_order'])}.",
        f"- R1: COMPLETE; median {first_phases['R1']['median_ms']} ms; prompt_n {first_phases['R1']['prompt_n']}.",
        f"- O: GATE_FAIL; rc {first_phases['O']['rc']}; allocation error at rep 13; no R2 phase.",
        "- Correction: the teardown settling guard now requires at least 10 samples and five equal samples; no engine, wheel, model, anchor, or PR change.",
        "",
        "## Provenance",
        "",
        f"- Reference server md5: {second['reference_server_md5']}.",
        f"- GGUF md5: {second['gguf_md5']}.",
        f"- Control wheel md5: {second['control_wheel_md5']}.",
        f"- Window A driver md5: {second['window_a_driver_md5']}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R246 terminal",
        "",
        f"Session=COMPLETE attempt=2 start={second_session['start_iso']} done={second_session['done_iso']} elapsed_s={second_session['elapsed_s']}",
        f"Attempt1=GATE_FAIL first_failed_phase=O elapsed_s={first_session['elapsed_s']}",
        "CAUSE=UNNAMED",
        "",
        "## Phase terminal",
        "",
        *[phase_line(item, second_run_plan) for item in second_phases],
        "",
        "## Reads",
        "",
        *[
            f"- ({label}) condition_met={str(item['condition_met']).lower()} outcome={item['outcome']}"
            for label, item in reads.items()
        ],
        f"- defect_verdict={second['read_evaluation']['defect_verdict']}",
        "",
        "## Correction record",
        "",
        "- Attempt 1 teardown used two samples; the O phase stopped on an allocation error at rep 13.",
        "- Attempt 2 used the one allowed correction round with a longer settling guard and completed all phases.",
        "",
        "## Provenance",
        "",
        f"- reference_server_md5={second['reference_server_md5']}",
        f"- gguf_md5={second['gguf_md5']}",
        f"- control_wheel_md5={second['control_wheel_md5']}",
        f"- window_a_driver_md5={second['window_a_driver_md5']}",
        "- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(terminal))
    print(
        json.dumps(
            {
                "result": str(ROOT / "RESULT.md"),
                "terminal": str(ROOT / "TERMINAL.md"),
                "attempt2_status": second["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
