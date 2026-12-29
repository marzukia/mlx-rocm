#!/usr/bin/env python3
"""Analyze the preserved partial R40i session without new measurements."""

import html
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "r40i_third", HERE / "r40i_third_analyze.py"
)
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
ROOT = A.ROOT


def main():
    session = A.BASE.read_env(ROOT / "results/session.env")
    build = A.BASE.read_env(ROOT / "results/restored-build.env")
    acceptance = A.BASE.read_env(ROOT / "results/acceptance.env")
    groups = (
        "paired/pr-round1",
        "paired/pr-round2",
        "paired/restored-round1",
        "paired/restored-round2",
    )
    arms = [A.make_arm(group) for group in groups]
    pr = [arm for arm in arms if "/pr-" in arm["session"]]
    restored = [arm for arm in arms if "/restored-" in arm["session"]]
    pr_summary = A.summarize(pr)
    restored_summary = A.summarize(restored)
    pr_mean = pr_summary["mean_round_median_ms"]
    restored_mean = restored_summary["mean_round_median_ms"]
    comparison = {
        "status": "PARTIAL_NO_FLAG_CELLS_ONLY",
        "missing_cells": ["restored-flag", "pr-flag", "single-variable-trace-pair"],
        "pr_mean_ms": pr_mean,
        "restored_mean_ms": restored_mean,
        "restored_minus_pr_ms": (
            restored_mean - pr_mean
            if pr_mean is not None and restored_mean is not None
            else None
        ),
        "r40h_pristine_pr_mean_ms": (
            A.R40H_PRISTINE_PR_MEAN
            if hasattr(A, "R40H_PRISTINE_PR_MEAN")
            else 151.81823447346687
        ),
        "known_good_trace_on_mean_ms": A.KNOWN_GOOD_TRACE_ON_MEAN,
        "pr_trace_on_mean_ms": A.PR_TRACE_ON_MEAN,
    }
    driver_log = (ROOT / "logs/driver.log").read_text(errors="replace")
    driver = {
        "done_line_present": "R40I-SESSION-DONE" in driver_log,
        "last_line": driver_log.splitlines()[-1] if driver_log.splitlines() else None,
    }
    bad_case = A.bad_case_record()
    analysis = {
        "status": "R40I_PARTIAL_TERMINAL_BANKED",
        "session": session,
        "build": build,
        "acceptance": acceptance,
        "driver": driver,
        "bad_case": bad_case,
        "arms": arms,
        "pr_summary": pr_summary,
        "restored_summary": restored_summary,
        "comparison": comparison,
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40i partial session terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: start={session.get('start_iso')} done={session.get('done_iso')} elapsed_s={session.get('elapsed_s')} cap_s={session.get('cap_s')} cap_stopped={session.get('cap_stopped')} rc={session.get('rc')} failed={session.get('failed')}.",
        f"DRIVER: done_line_present={driver['done_line_present']} last_line={driver['last_line']}.",
        f"BAD_CASE: {json.dumps(bad_case, sort_keys=True)}.",
        f"BUILD: {json.dumps(build, sort_keys=True)}.",
        f"ACCEPTANCE: {json.dumps(acceptance, sort_keys=True)}.",
        "METHOD: superseded partial run; no-flag cells only; decode FROZEN; no percentages in this terminal.",
        "",
    ]
    for arm in arms:
        A.emit(lines, arm)
        lines.append("")
    lines.extend(
        [
            "## Partial comparison",
            "",
            f"COMPARISON {json.dumps(comparison, sort_keys=True)}",
            "",
            "ASSERTIONS: no percentages; decode frozen; driver DONE present="
            + str(driver["done_line_present"])
            + ".",
            "",
        ]
    )
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in terminal")
    (ROOT / "terminal.md").write_text(terminal)
    (ROOT / "terminal.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40i partial terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "arms": len(arms),
                "driver_done": driver["done_line_present"],
                "percent_signs": terminal.count("%"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
