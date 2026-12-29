#!/usr/bin/env python3
"""Compute R40i full-logits deltas and top-10 stability from preserved arrays."""

import html
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["R40I_ROOT"]).resolve()
LABELS = ("restored-flag", "restored-noflag", "pr-flag")


def read_env(path):
    return dict(
        line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
    )


def main():
    payloads = {}
    for label in LABELS:
        payloads[label] = json.loads((ROOT / f"{label}.json").read_text())
    arrays = {label: np.load(ROOT / f"{label}-logits.npy") for label in LABELS}
    deltas = {}
    for left, right in (
        ("restored-flag", "restored-noflag"),
        ("restored-flag", "pr-flag"),
        ("restored-noflag", "pr-flag"),
    ):
        delta = np.abs(arrays[left] - arrays[right])
        deltas[f"{left}_vs_{right}"] = {
            "max_abs_logit_delta": float(delta.max()),
            "mean_abs_logit_delta": float(delta.mean()),
            "different_values": int(np.count_nonzero(delta)),
            "logits_shape": list(delta.shape),
        }
    top10 = {
        "restored_flag_vs_pr_flag_order_equal": payloads["restored-flag"][
            "top10_indices"
        ]
        == payloads["pr-flag"]["top10_indices"],
        "restored_noflag_vs_pr_flag_order_equal": payloads["restored-noflag"][
            "top10_indices"
        ]
        == payloads["pr-flag"]["top10_indices"],
        "restored_flag_order": payloads["restored-flag"]["top10_indices"],
        "restored_noflag_order": payloads["restored-noflag"]["top10_indices"],
        "pr_flag_order": payloads["pr-flag"]["top10_indices"],
        "verdict": (
            "MOVED_ON_RESTORED_FLAG_CELL"
            if payloads["restored-flag"]["top10_indices"]
            != payloads["pr-flag"]["top10_indices"]
            else "STABLE"
        ),
    }
    analysis = {
        "status": "R40I_TOP10_OPERATOR_FINDING",
        "session": read_env(ROOT / "session.env"),
        "payloads": payloads,
        "delta_magnitude": deltas,
        "top10_stability": top10,
        "operator_finding": {
            "status": "OPERATOR_FINDING_EXACTNESS",
            "delta_magnitude": deltas,
            "top10_stability": top10,
        },
    }
    (ROOT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40i top-10 and logits-delta terminal",
        "",
        f"STATUS: {analysis['status']}.",
        f"SESSION: {json.dumps(analysis['session'], sort_keys=True)}.",
        "METHOD: full logits captured for restored flag, restored no-flag, and PR flag with the frozen prompt; decode FROZEN; no percentages in this terminal.",
        "",
    ]
    for label in LABELS:
        lines.append(f"PAYLOAD {label}: " + json.dumps(payloads[label], sort_keys=True))
    lines.extend(
        [
            "",
            "DELTA_MAGNITUDE " + json.dumps(deltas, sort_keys=True),
            "",
            "TOP10_STABILITY " + json.dumps(top10, sort_keys=True),
            "",
            "ASSERTIONS: decode frozen; no percentages in this terminal.",
            "",
        ]
    )
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in terminal")
    (ROOT / "terminal.md").write_text(terminal)
    (ROOT / "terminal.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40i top-10 terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "delta_magnitude": deltas,
                "top10_stability": top10,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
