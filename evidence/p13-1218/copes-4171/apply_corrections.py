#!/usr/bin/env python3
"""Apply COPES-CHECK 4171 to derived R87/R88 cells without deleting history."""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WHEEL = "6552c32444b5a7a4edced958511af1e9"


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main():
    kernel_path = ROOT / "evidence/p13-1218/r87-attempt1/kernel-table.json"
    kernel = load(kernel_path)
    kernel.setdefault(
        "pre_4171_cloudy_ruling_figures", copy.deepcopy(kernel["cloudy_ruling_figures"])
    )
    kernel["cloudy_ruling_figures"].update(
        {
            "fix_prefill_attention_ms_per_pass": 38.2,
            "gate_requirement_ms": 27.557733,
            "prize_ceiling_ms": 34.63,
            "reference_attention_ms_per_pass": 3.5688,
            "reference_attention_launches_per_pass": 32,
            "reference_decode_ms_per_pass": 5.8305,
            "fix_wheel_md5": WHEEL,
        }
    )
    notes = []
    for note in kernel["audit_notes"]:
        if note.startswith("Cloudy's 9.45 ms REFERENCE attention figure"):
            note = "The pre-4171 9.45 ms REFERENCE attention figure is retained only as superseded mixture context; current PREFILL uses 3.5688 ms/pass at grid_x=8192 and DECODE uses 5.8305 ms/pass at grid_x=7680."
        if note not in notes:
            notes.append(note)
    audit_note = "COPES-CHECK 4171 supersedes the retired gate and mixed attention cells; pre_4171 values are preserved beside the corrected cells."
    if audit_note not in notes:
        notes.append(audit_note)
    kernel["audit_notes"] = notes
    for row in kernel["comparison"]:
        if row["leg"] == "FIX" and row["class"] == "prefill attention":
            row.setdefault("pre_4171_cloudy", row["cloudy"])
            row["cloudy"] = "38.2 ms/pass; 373 launches / 12 passes"
        if row["leg"] == "REFERENCE" and row["class"] == "attention":
            row.setdefault("pre_4171_cloudy", row["cloudy"])
            row["cloudy"] = (
                "3.5688 ms/pass PREFILL grid_x=8192; 5.8305 ms/pass DECODE grid_x=7680"
            )
    save(kernel_path, kernel)

    results_path = ROOT / "evidence/p13-1218/r87-attempt1/results.json"
    results = load(results_path)
    results.setdefault("pre_4171_correction", copy.deepcopy(results["correction"]))
    results["correction"].update(
        {
            "gate_requirement_ms": 27.557733,
            "prize_ceiling_ms": 34.63,
            "fix_wheel_md5": WHEEL,
            "copes_check": "4171",
        }
    )
    save(results_path, results)

    analysis_path = ROOT / "evidence/p13-1218/r88-zero-card/r88-analysis.json"
    analysis = load(analysis_path)
    analysis.setdefault(
        "pre_4171_cloudy_ruling_figures",
        copy.deepcopy(analysis["cloudy_ruling_figures"]),
    )
    analysis["cloudy_ruling_figures"].update(
        {
            "fix_prefill_attention_ms_per_pass": 38.2,
            "gate_requirement_ms": 27.557733,
            "prize_ceiling_ms": 34.63,
            "reference_attention_ms_per_pass": 3.5688,
            "reference_decode_ms_per_pass": 5.8305,
            "fix_wheel_md5": WHEEL,
        }
    )
    analysis.setdefault(
        "pre_4171_rate_arithmetic", copy.deepcopy(analysis["rate_arithmetic"])
    )
    rate = analysis["rate_arithmetic"]
    work = rate["work_per_pass_tflops"]
    rate.update(
        {
            "fix_attention_ms_per_pass": 38.2,
            "reference_attention_ms_per_pass": 3.5688,
            "fix_tflops_per_s": work / (38.2 / 1000),
            "reference_tflops_per_s": work / (3.5688 / 1000),
            "caveat": "COPES-CHECK 4171 steady prefill basis; host-tail conversion limit remains 154.78 ms wall versus 124.5 ms in-pass span.",
        }
    )
    rate["gap_ratio"] = rate["reference_tflops_per_s"] / rate["fix_tflops_per_s"]
    half = rate["causal_mask_half_work"]
    half["fix_tflops_per_s"] = half["work_per_pass_tflops"] / (38.2 / 1000)
    half["reference_tflops_per_s"] = half["work_per_pass_tflops"] / (3.5688 / 1000)
    half["gap_ratio"] = half["reference_tflops_per_s"] / half["fix_tflops_per_s"]
    analysis["prediction"] = (
        "A compact-KV candidate must state how its inner loop differs from flash_opt at file:line; "
        "fitting 32768 B dynamic LDS alone does not buy speed."
    )
    analysis["r90_contingent"] = False
    analysis["r90_status"] = "ZERO_CARD_FILE_READ_COMPLETE"
    analysis["r91_status"] = "FILE_WORK_COMPLETE"
    save(analysis_path, analysis)

    note = (
        "COPES-CHECK 4171 SUPERSESSION: the derived cells in this file are corrected by "
        "evidence/p13-1218/copes-4171/apply_corrections.py; prior values are preserved in pre_4171 keys. "
        "Current requirement=27.557733 ms on fix wheel 6552c32444b5a7a4edced958511af1e9; "
        "steady prefill=38.2 ms/pass; reference PREFILL=3.5688 ms/pass; ceiling=34.63 ms/pass.\n"
    )
    for relative in [
        "evidence/p13-1218/r87-attempt1/terminal.md",
        "evidence/p13-1218/r88-zero-card/terminal.md",
    ]:
        path = ROOT / relative
        text = path.read_text()
        if note not in text:
            path.write_text(note + text)
    print("COPES_4171_CELLS_APPLIED")


if __name__ == "__main__":
    main()
