#!/usr/bin/env python3
"""Recompute and publish the preserved R255 attempt without using the card."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE.parent
spec = importlib.util.spec_from_file_location(
    "r255_driver_for_analysis", HERE / "r255_driver.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def load_phases():
    root = Path(os.environ.get("R255_ANALYSIS_ROOT", "/var/tmp/r255-runs"))
    phases = []
    for label in driver.ALL_LABELS:
        path = root / f"{label}.json"
        if path.exists():
            phases.append(json.loads(path.read_text()))
    return root, phases


def self_test():
    phases = []
    for label, spec in driver.ARM_SPECS.items():
        walls = (
            [101.778522] * spec["steady"]
            if spec["kind"] == "reference"
            else [130.0] * spec["steady"]
        )
        phases.append(
            {
                "label": label,
                "status": "COMPLETE",
                "rc": 0,
                "identity": {"status": "MATCH"},
                "closure_gate_pass": True,
                "walls_ms": walls,
                "control_wheel_md5": "test",
                "control_head": "test",
            }
        )
    good = driver.evaluate(phases)
    assert good["status"] == "EVALUATED"
    bad = [dict(item) for item in phases]
    bad[1]["identity"] = {"status": "OUTPUT_MOVE"}
    rejected = driver.evaluate(bad)
    assert (
        rejected["status"] == "VOID_AS_EXECUTED" and "S1-1" in rejected["invalid_arms"]
    )
    return {"known_good": "PASS", "planted_bad": "PASS"}


def main():
    root, phases = load_phases()
    if not phases:
        raise RuntimeError("NO_PHASE_RESULTS")
    tests = self_test()
    evaluation = driver.evaluate(phases)
    analysis_path = root / "analysis.json"
    stored = json.loads(analysis_path.read_text()) if analysis_path.exists() else {}
    stored_evaluation = stored.get("read_evaluation")
    match = stored_evaluation is None or stored_evaluation == evaluation
    if not match:
        raise RuntimeError("EVALUATOR_MISMATCH")
    recomputed = {
        "status": evaluation.get("status"),
        "read_evaluation": evaluation,
        "arm_values": evaluation.get("arm_values", {}),
        "invalid_arms": evaluation.get("invalid_arms", []),
        "selftest": tests,
        "recomputation_match": match,
        "source_analysis": str(analysis_path),
    }
    (root / "analysis-recomputed.json").write_text(
        json.dumps(recomputed, indent=2, sort_keys=True) + "\n"
    )
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        driver.terminal_report(phases, evaluation)
    session = stored.get("session", {})
    header = [
        "# R255 terminal",
        "",
        f"Session={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')} status={stored.get('status', evaluation.get('status'))}",
        "",
        "Raw witness: attempt1/driver-output.log and attempt1/session.log when banked.",
        "",
    ]
    (root / "TERMINAL.md").write_text(
        "\n".join(header + output.getvalue().splitlines()) + "\n"
    )
    lines = [
        "# R255 candidate-state result",
        "",
        f"Status: {stored.get('status', evaluation.get('status'))}. Recomputed evaluation: {evaluation.get('status')}. Selftest: {tests}. Cause: UNNAMED.",
        f"Session start={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')}.",
        "",
        "## Arm terminal",
        "",
    ]
    for label in driver.ALL_LABELS:
        item = next((item for item in phases if item.get("label") == label), None)
        if item is None:
            lines.append(f"- {label}: NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        lines.append(
            f"- {label}: rc={item.get('rc', 'NOT_RUN')} median_ms={values.get('median_ms', item.get('median_ms', 'NOT_RUN'))} spread_ms={values.get('spread_ms', item.get('spread_ms', 'NOT_RUN'))} status={item.get('status')} identity={(item.get('identity') or {}).get('status', 'NOT_APPLICABLE_REFERENCE')} error={item.get('error')}"
        )
    lines += ["", "## Disjunctive reads", ""]
    for letter in "abcdefg":
        lines.append(
            f"- {letter}: {json.dumps(evaluation.get('reads', {}).get(letter, {}), sort_keys=True)}"
        )
    lines += [
        "",
        "## Provenance",
        "",
        f"- Recomputed artifact: analysis-recomputed.json. Stored analysis: {analysis_path.name}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.",
        "",
    ]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": evaluation.get("status"),
                "recomputation_match": match,
                "selftest": tests,
                "phase_count": len(phases),
                "terminal": str(root / "TERMINAL.md"),
                "result": str(root / "RESULT.md"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
