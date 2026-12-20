#!/usr/bin/env python3
"""Apply Cloudy's R97 matrix-parity population corrections without deleting history."""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "evidence/p13-1218/r97-matrix-parity"
R87 = ROOT / "evidence/p13-1218/r87-attempt1"
R88 = ROOT / "evidence/p13-1218/r88-zero-card"
PRE = PACKET / "pre-r97"
FIX_PREFILL = 67.72244941666668
REF_PREFILL = 60.74872119999986
REF_DECODE = 5.258183799999999
REF_MIXED = 66.00690499999986


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def correction_payload():
    return {
        "status": "R97_FILE_ONLY_MATRIX_PARITY_CORRECTION",
        "verdict": "FIX_IS_APPROX_6_TO_7_MS_SLOWER_ON_PREFILL_MATRIX_WORK_NOT_LEVEL",
        "fix_prefill_cijk_ms_per_pass": FIX_PREFILL,
        "reference_prefill_mul_mat_q_ms_per_pass": REF_PREFILL,
        "reference_one_token_decode_matvec_ms_per_pass": REF_DECODE,
        "reference_mixed_total_ms_per_pass": REF_MIXED,
        "decompositions": {
            "fix": "prefill Cijk matrix only; no decode matvec added",
            "reference": "60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode mul_mat_vec_q = 66.006905 ms mixed",
        },
        "like_for_like": "Cloudy's ruling range is ours ~66.5-67.4 ms versus reference 60.7487 ms, about 6-7 ms slower; the tracked R87 re-read is 67.722449417 versus 60.748721200 ms.",
        "history": "pre-r97/ preserves the prior derived cells; raw trace rows are unchanged",
    }


def correct_kernel_table():
    path = R87 / "kernel-table.json"
    data = load(path)
    data.setdefault(
        "pre_r97_cloudy_ruling_figures", copy.deepcopy(data["cloudy_ruling_figures"])
    )
    data["cloudy_ruling_figures"].update(
        {
            "fix_matrix_prefill_ms_per_pass": FIX_PREFILL,
            "reference_matrix_prefill_matmul_ms_per_pass": REF_PREFILL,
            "reference_decode_matvec_ms_per_pass": REF_DECODE,
            "reference_matrix_mixed_ms_per_pass": REF_MIXED,
            "matrix_parity_verdict": "FIX_APPROX_6_TO_7_MS_SLOWER_NOT_LEVEL",
        }
    )
    data["cloudy_ruling_figures"]["reference_matrix_ms_per_pass"] = REF_PREFILL
    for row in data["comparison"]:
        if row["leg"] == "FIX" and row["class"] == "matrix":
            row.setdefault("pre_r97_cloudy", row["cloudy"])
            row["cloudy"] = (
                "67.72 ms/pass prefill Cijk; reference prefill=60.7487 ms/pass; FIX ~6-7 ms slower, not level"
            )
            row["population"] = "prefill matrix only"
        if row["leg"] == "REFERENCE" and row["class"] == "matrix":
            row.setdefault("pre_r97_cloudy", row["cloudy"])
            row["cloudy"] = (
                "60.7487 ms/pass prefill mul_mat_q + 5.2582 ms/pass one-token decode matvec = 66.0069 ms/pass mixed; not a parity cell"
            )
            row["population"] = (
                "mixed prefill plus one-token decode; prefill-only value is the first term"
            )
    note = "R97: the former 67.72 versus 66.01 level comparison mixed populations. Prefill-only comparison is FIX slower by about 6-7 ms, not level."
    if note not in data["audit_notes"]:
        data["audit_notes"].append(note)
    save(path, data)

    results_path = R87 / "results.json"
    results = load(results_path)
    results["matrix_parity_correction"] = correction_payload()
    save(results_path, results)


def correct_r87_terminal():
    path = R87 / "terminal.md"
    text = (PRE / "r87-terminal.md").read_text()
    lines = []
    for line in text.splitlines():
        if line.startswith("| FIX | matrix |"):
            line = "| FIX | matrix (prefill Cijk) | 13.318053999999995 ms/rep; 125 launches/rep; Cijk family=66.54124100000003 ms/rep; 125 launches/rep | 67.72 ms/pass; reference prefill=60.7487 ms/pass; FIX ~6-7 ms slower, not level | launches=1503; GPU ms/pass=67.722449417 |"
        if line.startswith("| REFERENCE | matrix |"):
            line = "| REFERENCE | matrix (mixed population) | 62.18029200000004 ms/rep; 255 launches/rep | 60.7487 ms/pass prefill + 5.2582 ms/pass one-token decode = 66.0069 ms/pass mixed; not a parity cell | launches=2808; GPU ms/pass=66.006905000 |"
        lines.append(line)
    header = "R97 MATRIX PARITY CORRECTION: the former ours 67.72 versus reference 66.01 level line compared mixed populations. The reference decomposition is 60.7487212 ms prefill mul_mat_q plus 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level. The tracked FIX re-read is 67.722449417 ms versus reference prefill 60.748721200 ms. Raw exact-kernel rows are unchanged.\n"
    path.write_text(header + "\n".join(lines) + "\n")


def correct_r88():
    path = R88 / "r88-analysis.json"
    data = load(path)
    data["matrix_parity_correction"] = correction_payload()
    data.setdefault(
        "pre_r97_matrix_parity",
        {"note": "prior mixed-population cells preserved in pre-r97/"},
    )
    data["cloudy_ruling_figures"].update(
        {
            "fix_matrix_prefill_ms_per_pass": FIX_PREFILL,
            "reference_matrix_prefill_matmul_ms_per_pass": REF_PREFILL,
            "reference_decode_matvec_ms_per_pass": REF_DECODE,
            "reference_matrix_mixed_ms_per_pass": REF_MIXED,
        }
    )
    save(path, data)
    terminal = R88 / "terminal.md"
    text = terminal.read_text()
    marker = "R97 MATRIX PARITY CORRECTION:"
    if marker not in text:
        header = (
            marker
            + " the former ours 67.72 versus reference 66.01 level line compared mixed populations. Reference = 60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level. The tracked FIX re-read is 67.722449417 ms versus reference prefill 60.748721200 ms. Raw exact-kernel rows are unchanged.\n"
        )
        terminal.write_text(header + text)


def correct_pr_body():
    path = ROOT / "evidence/p13-1218/r72-pr/pr-body.md"
    text = path.read_text()
    marker = "## 9C. R97 matrix parity correction"
    if marker not in text:
        section = """## 9C. R97 matrix parity correction

- Population correction: the former ours 67.72 versus reference 66.01 level line compared mixed populations. The reference total is 60.7487212 ms prefill `mul_mat_q` plus 5.2581838 ms one-token decode `mul_mat_vec_q` = 66.006905 ms mixed.
- Like-for-like prefill matrix work: Cloudy's ruling range is ours ~66.5-67.4 ms versus reference 60.7487 ms, so we are approximately 6-7 ms slower, not level. The tracked R87 re-read is 67.722449417 ms versus 60.748721200 ms. Raw exact-kernel rows are unchanged; prior derived cells are preserved in `evidence/p13-1218/r97-matrix-parity/pre-r97/`.

"""
        text = text.replace("## 9. Check lines", section + "## 9. Check lines", 1)
        path.write_text(text)


def append_changelog():
    path = ROOT / "GATE-CHANGELOG.md"
    text = path.read_text()
    marker = "P13.2b R97 MATRIX PARITY CORRECTION"
    if marker not in text:
        row = "| **P13.2b R97 MATRIX PARITY CORRECTION: the former ours 67.72 versus reference 66.01 level line compared mixed populations. Reference = 60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level; tracked FIX re-read = 67.722449417 ms versus reference prefill 60.748721200 ms. File-only correction; raw traces and exact-kernel rows unchanged; prior cells preserved in evidence/p13-1218/r97-matrix-parity/pre-r97/.** | Cloudy R97 file-only order; evidence/p13-1218/r97-matrix-parity/. |\n"
        path.write_text(text.rstrip() + "\n" + row)


def main():
    correct_kernel_table()
    correct_r87_terminal()
    correct_r88()
    correct_pr_body()
    append_changelog()
    save(PACKET / "corrections.json", correction_payload())
    (PACKET / "terminal.md").write_text(
        "# R97 matrix-parity corrections\n\n"
        "STATUS: R97_FILE_ONLY_MATRIX_PARITY_CORRECTION. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.\n\n"
        "The former ours 67.72 versus reference 66.01 level line compared mixed populations. Reference = 60.7487212 ms prefill mul_mat_q + 5.2581838 ms one-token decode matvec = 66.006905 ms mixed. Like-for-like prefill matrix work is FIX ~6-7 ms slower, not level. The tracked FIX re-read is 67.722449417 ms versus reference prefill 60.748721200 ms.\n\n"
        "UPDATED SURFACES: GATE-CHANGELOG.md, R87 terminal and derived JSON, R88 terminal and analysis JSON, and the PR body. Raw exact-kernel rows are unchanged. Prior derived cells are preserved in pre-r97/.\n\n"
        "WRAP DETECTOR: run scripts/line_wrap_check.py on the corrected markdown surfaces and record the count in wrap-result.json.\n"
    )
    print(json.dumps(correction_payload(), sort_keys=True))


if __name__ == "__main__":
    main()
