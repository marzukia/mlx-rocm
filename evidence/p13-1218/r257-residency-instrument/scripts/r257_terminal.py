#!/usr/bin/env python3
"""Recompute and publish the preserved R257b attempt without using the card."""

import contextlib
import copy
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE.parent
spec = importlib.util.spec_from_file_location("r257_driver_for_analysis", HERE / "r257_driver.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def load_phases():
    root = Path(os.environ.get("R255_ANALYSIS_ROOT", "/var/tmp/r257-runs"))
    phases = []
    for label in driver.ALL_LABELS:
        path = root / f"{label}.json"
        if path.exists():
            phases.append(json.loads(path.read_text()))
    return root, phases


def self_test():
    phases = []
    for label, spec in driver.ARM_SPECS.items():
        walls = [130.0] * spec["steady"]
        item = {"label": label, "status": "COMPLETE", "rc": 0, "identity": {"status": "MATCH"}, "closure_gate_pass": True, "walls_ms": walls, "control_wheel_md5": "test", "control_head": "test", "r257_load_witness_pass": True}
        if label == "R257-MAX":
            item["r255_repetitions"] = [{"cold": False, "hits": 0} for _ in range(spec["steady"])]
        phases.append(item)
    good = driver.evaluate(phases)
    assert good["status"] == "EVALUATED"
    missing = [dict(item) for item in phases]
    for item in missing:
        if item["label"] == "R257-DEFAULT":
            item["r257_load_witness_pass"] = False
    missing_evaluation = driver.evaluate(missing)
    assert missing_evaluation["status"] == "EVALUATED" and "R257-DEFAULT" in missing_evaluation["null_arms"]
    all_bad = [dict(item) for item in phases]
    for item in all_bad:
        item["identity"] = {"status": "OUTPUT_MOVE"}
    assert driver.evaluate(all_bad)["status"] == "VOID_AS_EXECUTED"
    null_case = [dict(item) for item in phases]
    for item in null_case:
        if item["label"] == "R257-MAX":
            item["r255_repetitions"] = [{"cold": False, "hits": 125} for _ in range(driver.ARM_SPECS["R257-MAX"]["steady"])]
    null_evaluation = driver.evaluate(null_case)
    assert null_evaluation["status"] == "EVALUATED" and null_evaluation["null_arms"] == ["R257-MAX"]
    assert null_evaluation["reads"]["a"]["outcome"] == "UNJUDGED"
    return {"known_good": "PASS", "planted_bad": "PASS", "load_witness": "PASS", "leg_failure": "PASS", "s3_counter": "PASS"}


def self_test_r255c_unused():
    phases = []
    for label, spec in driver.ARM_SPECS.items():
        walls = [101.778522] * spec["steady"] if spec["kind"] == "reference" else [130.0] * spec["steady"]
        item = {"label": label, "status": "COMPLETE", "rc": 0, "identity": {"status": "MATCH"}, "closure_gate_pass": True, "walls_ms": walls, "control_wheel_md5": "test", "control_head": "test"}
        if label.startswith("S3b-"):
            item["r255_repetitions"] = [{"cold": False, "hits": 0} for _ in range(spec["steady"])]
        phases.append(item)
    good = driver.evaluate(phases)
    assert good["status"] == "EVALUATED"
    one_bad = [dict(item) for item in phases]
    one_bad[0]["identity"] = {"status": "OUTPUT_MOVE"}
    excluded = driver.evaluate(one_bad)
    assert excluded["status"] == "EVALUATED" and "S3b-1" in excluded["invalid_arms"]
    all_bad = [dict(item) for item in phases]
    for item in all_bad:
        if item["label"].startswith("S3b-"):
            item["identity"] = {"status": "OUTPUT_MOVE"}
    assert driver.evaluate(all_bad)["status"] == "VOID_AS_EXECUTED"
    null_case = [dict(item) for item in phases]
    for item in null_case:
        if item["label"] == "S3b-1":
            item["r255_repetitions"] = [{"cold": False, "hits": 125} for _ in range(driver.ARM_SPECS["S3b-1"]["steady"])]
    null_evaluation = driver.evaluate(null_case)
    assert null_evaluation["status"] == "EVALUATED" and null_evaluation["null_arms"] == ["S3b-1"]
    assert null_evaluation["reads"]["c"]["outcome"] == "BYTE_CAP_KNOB_DOES_NOT_EXIST"
    reference_case = [dict(item) for item in phases]
    for item in reference_case:
        if item["label"] == "S6-TAIL":
            item["status"] = "GATE_FAIL"
            item["rc"] = 1
    reference_evaluation = driver.evaluate(reference_case)
    assert reference_evaluation["reference_absent"] is True
    assert reference_evaluation["reads"]["e"]["outcome"] == "REFERENCE_ABSENT"
    return {"known_good": "PASS", "planted_bad": "PASS", "per_arm_exclusion": "PASS", "leg_failure": "PASS", "s3_counter": "PASS", "reference_absent": "PASS"}


def self_test_r255b_unused():
    phases = []
    for label, spec in driver.ARM_SPECS.items():
        walls = [101.778522] * spec["steady"] if spec["kind"] == "reference" else [130.0] * spec["steady"]
        item = {"label": label, "status": "COMPLETE", "rc": 0, "identity": {"status": "MATCH"}, "closure_gate_pass": True, "walls_ms": walls, "control_wheel_md5": "test", "control_head": "test"}
        if label.startswith("S3-"):
            item["r255_repetitions"] = [{"cold": False, "hits": 0} for _ in range(spec["steady"])]
        phases.append(item)
    good = driver.evaluate(phases)
    assert good["status"] == "EVALUATED"
    bad = [dict(item) for item in phases]
    bad[0]["identity"] = {"status": "OUTPUT_MOVE"}
    rejected = driver.evaluate(bad)
    assert rejected["status"] == "VOID_AS_EXECUTED" and "S1-1" in rejected["invalid_arms"]
    null_case = [dict(item) for item in phases]
    for item in null_case:
        if item["label"] == "S3-1":
            item["r255_repetitions"] = [{"cold": False, "hits": 125} for _ in range(driver.ARM_SPECS["S3-1"]["steady"])]
    null_evaluation = driver.evaluate(null_case)
    assert null_evaluation["status"] == "EVALUATED" and null_evaluation["null_arms"] == ["S3-1"]
    assert null_evaluation["reads"]["h"]["outcome"] == "S3_NULL_ARMS"
    reference_case = [dict(item) for item in phases]
    for item in reference_case:
        if item["label"] == "S6-TAIL":
            item["status"] = "GATE_FAIL"
            item["rc"] = 1
    reference_evaluation = driver.evaluate(reference_case)
    assert reference_evaluation["reference_absent"] is True
    assert reference_evaluation["reads"]["i"]["outcome"] == "REFERENCE_ABSENT"
    assert reference_evaluation["percentage_from_round"] == "WITHHELD_REFERENCE_ABSENT"
    return {"known_good": "PASS", "planted_bad": "PASS", "s3_counter": "PASS", "reference_absent": "PASS"}


def apply_ruling_4374(evaluation):
    amended = copy.deepcopy(evaluation)
    read_c = amended.get("reads", {}).get("c", {})
    if read_c.get("null_arms"):
        read_c["outcome"] = "INSTRUMENT_STRIPS_KNOB"
        read_c["knob_family_status"] = "OPEN_INSTRUMENT_FIX_REQUIRED"
        read_c["residency_question_status"] = "OPEN"
        read_c["amendment"] = "RULING-4374"
        amended["knob_family_status"] = "OPEN_INSTRUMENT_FIX_REQUIRED"
        amended["residency_question_open"] = True
        amended["amendment"] = "RULING-4374"
    return amended


def reconciliation():
    meta = {"FILE-COUNT.txt", "MANIFEST.md", "MD5SUMS", "line-wrap.json", "path-scan.json", "reference-commit.json", "scrub-manifest.json", "verification.env"}
    payload = [path for path in BANK.rglob("*") if path.is_file() and str(path.relative_to(BANK)) not in meta and "__pycache__" not in path.parts and path.suffix != ".pyc"]
    manifest_path = BANK / "MANIFEST.md"
    manifest_lines = [line for line in manifest_path.read_text().splitlines() if line.startswith("- ")] if manifest_path.exists() else []
    return {"payload_files": len(payload), "manifest_lines": len(manifest_lines), "match": len(payload) == len(manifest_lines)}


def main():
    root, phases = load_phases()
    if not phases:
        raise RuntimeError("NO_PHASE_RESULTS")
    tests = self_test()
    original_evaluation = driver.evaluate(phases)
    analysis_path = root / "analysis.json"
    stored = json.loads(analysis_path.read_text()) if analysis_path.exists() else {}
    stored_evaluation = stored.get("read_evaluation")
    match = stored_evaluation is None or stored_evaluation == original_evaluation
    if not match:
        raise RuntimeError("EVALUATOR_MISMATCH")
    amendment = os.environ.get("R255C_AMENDMENT") == "1"
    evaluation = apply_ruling_4374(original_evaluation) if amendment else original_evaluation
    if amendment:
        assert evaluation["reads"]["c"]["outcome"] == "INSTRUMENT_STRIPS_KNOB"
        tests["ruling_4374"] = "PASS"
    reconciliation_info = reconciliation()
    recomputed = {"status": evaluation.get("status"), "read_evaluation": evaluation, "original_read_evaluation": original_evaluation, "arm_values": evaluation.get("arm_values", {}), "invalid_arms": evaluation.get("invalid_arms", []), "selftest": tests, "recomputation_match": match, "amendment": "RULING-4374" if amendment else None, "reconciliation": reconciliation_info, "source_analysis": str(analysis_path)}
    (root / "analysis-recomputed.json").write_text(json.dumps(recomputed, indent=2, sort_keys=True) + "\n")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        driver.terminal_report(phases, evaluation)
    session = stored.get("session", {})
    header = [f"# R257b terminal", "", f"Session={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')} status={stored.get('status', evaluation.get('status'))}", "", "Raw witness: preserved R257b driver output and session log when banked.", ""]
    (root / "TERMINAL.md").write_text("\n".join(header + output.getvalue().splitlines()) + "\n")
    lines = ["# R257b candidate-state result", "", f"Status: {stored.get('status', evaluation.get('status'))}. Recomputed evaluation: {evaluation.get('status')}. Selftest: {tests}. Cause: UNNAMED.", f"Session start={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')}.", "", "## Arm terminal", ""]
    for label in driver.ALL_LABELS:
        item = next((item for item in phases if item.get("label") == label), None)
        if item is None:
            lines.append(f"- {label}: NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        lines.append(f"- {label}: rc={item.get('rc', 'NOT_RUN')} median_ms={values.get('median_ms', item.get('median_ms', 'NOT_RUN'))} spread_ms={values.get('spread_ms', item.get('spread_ms', 'NOT_RUN'))} status={item.get('status')} identity={(item.get('identity') or {}).get('status', 'NOT_APPLICABLE_REFERENCE')} error={item.get('error')}")
    lines += ["", "## Disjunctive reads", ""]
    for letter in "abc":
        lines.append(f"- {letter}: {json.dumps(evaluation.get('reads', {}).get(letter, {}), sort_keys=True)}")
    lines += ["", "## Provenance", "", f"- Recomputed artifact: analysis-recomputed.json. Stored analysis: {analysis_path.name}.", f"- Analysis amendment: {'RULING-4374' if amendment else 'NONE'}.", "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED. No percentage is published from this round.", ""]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    with (root / "TERMINAL.md").open("a") as handle:
        handle.write(f"R257-RECONCILIATION payload_files={reconciliation_info['payload_files']} manifest_lines={reconciliation_info['manifest_lines']} match={str(reconciliation_info['match']).lower()}\n")
    with (root / "RESULT.md").open("a") as handle:
        handle.write(f"- Reconciliation: payload_files={reconciliation_info['payload_files']} manifest_lines={reconciliation_info['manifest_lines']} match={str(reconciliation_info['match']).lower()}\n")
    print(json.dumps({"status": evaluation.get("status"), "recomputation_match": match, "selftest": tests, "amendment": "RULING-4374" if amendment else None, "reconciliation": reconciliation_info, "phase_count": len(phases), "terminal": str(root / "TERMINAL.md"), "result": str(root / "RESULT.md")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
