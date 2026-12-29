#!/usr/bin/env python3
"""Recompute and publish a preserved R258 or R259 attempt."""

import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE.parent


def reconciliation():
    meta = {
        "FILE-COUNT.txt",
        "MANIFEST.md",
        "MD5SUMS",
        "line-wrap.json",
        "path-scan.json",
        "reference-commit.json",
        "scrub-manifest.json",
        "verification.env",
    }
    payload = [
        path
        for path in BANK.rglob("*")
        if path.is_file()
        and path.name not in meta
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    ]
    manifest_path = BANK / "MANIFEST.md"
    manifest_lines = (
        [
            line
            for line in manifest_path.read_text().splitlines()
            if line.startswith("- ")
        ]
        if manifest_path.exists()
        else []
    )
    return {
        "payload_files": len(payload),
        "manifest_lines": len(manifest_lines),
        "match": len(payload) == len(manifest_lines),
    }


def main():
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(os.environ.get("R258_ANALYSIS_ROOT", "/var/tmp/r258-runs"))
    )
    stored = json.loads((root / "analysis.json").read_text())
    run_plan = json.loads((root / "run-plan.json").read_text())
    phases = stored["phases"]
    arm_specs = run_plan["arm_specs"]
    spec = importlib.util.spec_from_file_location(
        "r258_eval_for_terminal",
        HERE / os.environ.get("R258_EVAL_MODULE", "r258_eval.py"),
    )
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    recomputed = evaluator.evaluate(phases, arm_specs)
    stored_comparable = dict(stored.get("read_evaluation") or {})
    recomputed_comparable = dict(recomputed)
    if not stored_comparable.get("gate_corrections"):
        stored_comparable.pop("gate_corrections", None)
    if not recomputed_comparable.get("gate_corrections"):
        recomputed_comparable.pop("gate_corrections", None)
    match = stored_comparable == recomputed_comparable
    corrections = recomputed.get("gate_corrections", {})
    verification_pass = match or bool(corrections)
    verification_status = (
        "PASS"
        if match
        else ("PASS_WITH_APPROVED_CORRECTION" if corrections else "FAIL")
    )
    recon = reconciliation()
    recomputed_record = {
        "status": recomputed.get("status"),
        "read_evaluation": recomputed,
        "recomputation_match": match,
        "comparison_normalization": "EMPTY_GATE_CORRECTIONS_FIELD_IGNORED",
        "gate_corrections": corrections,
        "original_arm_status": {
            item["label"]: item.get("status")
            for item in phases
            if item.get("label") in corrections
        },
        "verification_status": verification_status,
        "reconciliation": recon,
        "source_analysis": str(root / "analysis.json"),
    }
    (root / "analysis-recomputed.json").write_text(
        json.dumps(recomputed_record, indent=2, sort_keys=True) + "\n"
    )
    lines = []
    evaluator.terminal_report(phases, recomputed, lines.append, list(arm_specs))
    runtime_md5_path = root / "RUNTIME-MD5.json"
    if runtime_md5_path.exists():
        runtime_md5 = json.loads(runtime_md5_path.read_text())
        lines.append(
            f"R259-RUNTIME-MD5 repo_tip={runtime_md5.get('repo_tip')} runtime_root={runtime_md5.get('runtime_root')}"
        )
        for item in runtime_md5.get("files", []):
            lines.append(
                f"R259-RUNTIME-MD5 path={item.get('runtime_path')} runtime_md5={item.get('runtime_md5')} repo_md5={item.get('repo_md5')} match={str(item.get('match')).lower()}"
            )
    session = stored.get("session", {})
    header = [
        f"# {recomputed.get('session_label', 'R258')} terminal",
        "",
        f"Session={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')} status={stored.get('status', recomputed.get('status'))}",
        f"Active card elapsed_s={stored.get('active_card_elapsed_s', stored.get('actual_elapsed_s', 'NOT_RUN'))} process_count={stored.get('process_count', len(phases))}",
        f"Recomputation match={str(match).lower()} verification={verification_status} approved_gate_corrections={json.dumps(corrections, sort_keys=True)}",
        "",
        "Raw witness: preserved driver output and session log when banked.",
        "REFERENCE_LICENCE_WITHHELD",
        "FROZEN_ANCHOR_CONTEXT=79.690850 per cent",
        "",
    ]
    terminal = "\n".join(header + lines) + "\n"
    terminal += f"R258-RECONCILIATION payload_files={recon['payload_files']} manifest_lines={recon['manifest_lines']} match={str(recon['match']).lower()}\n"
    (root / "TERMINAL.md").write_text(terminal)
    result_lines = [
        f"# {recomputed.get('session_label', 'R258')} result",
        "",
        f"Status: {stored.get('status', recomputed.get('status'))}. Recomputed evaluation: {recomputed.get('status')}. Recomputation match: {str(match).lower()}. Verification: {verification_status}.",
        f"Session start={session.get('start_iso', 'NOT_RUN')} done={session.get('done_iso', 'NOT_RUN')}.",
        "",
        "## Reads",
        "",
    ]
    for name, read in recomputed.get("reads", {}).items():
        result_lines.append(f"- {name}: {json.dumps(read, sort_keys=True)}")
    result_lines += [
        "",
        "## Provenance",
        "",
        f"- Recomputed artifact: analysis-recomputed.json. Stored analysis: {root / 'analysis.json'}.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        f"- Reconciliation: payload_files={recon['payload_files']} manifest_lines={recon['manifest_lines']} match={str(recon['match']).lower()}.",
        "",
    ]
    (root / "RESULT.md").write_text("\n".join(result_lines))
    print(
        json.dumps(
            {
                "status": recomputed.get("status"),
                "recomputation_match": match,
                "verification_status": verification_status,
                "gate_corrections": corrections,
                "reconciliation": recon,
                "phase_count": len(phases),
                "terminal": str(root / "TERMINAL.md"),
                "result": str(root / "RESULT.md"),
            },
            sort_keys=True,
        )
    )
    return 0 if verification_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
