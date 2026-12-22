#!/usr/bin/env python3
"""Compute the RULING 4290/4291 four-field board for one matrix arm."""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r198_chunked_board.py CONTROL_NPY CANDIDATE_NPY OUT_JSON")
    control_path, candidate_path, out_path = map(Path, sys.argv[1:])
    control = np.load(control_path, allow_pickle=False).astype(np.float64).ravel()
    candidate = np.load(candidate_path, allow_pickle=False).astype(np.float64).ravel()
    if control.shape != candidate.shape or control.size != 200064:
        raise RuntimeError(f"unexpected logits shape {control.shape} vs {candidate.shape}")
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    steps = relative * 256.0
    control_order = np.argsort(-control, kind="stable")
    candidate_order = np.argsort(-candidate, kind="stable")
    ranks = np.empty(candidate.size, dtype=np.int64)
    ranks[candidate_order] = np.arange(candidate.size)
    leading = ranks[control_order[:64]]
    ratio = np.divide(candidate, control, out=np.full_like(candidate, np.nan), where=control != 0)
    p5, p95 = np.nanpercentile(ratio, [5, 95])
    result = {
        "array_description": "one output step across 200064 vocabulary slots; never per-position",
        "rank_convention": "zero-based ranks; random baseline is the median of 0..N-1",
        "random_rank_baseline": float((control.size - 1) / 2),
        "changed_elements": int(np.count_nonzero(delta > 0)),
        "total_elements": int(delta.size),
        "mean_bfloat16_steps": float(np.mean(steps)),
        "worst_bfloat16_steps": float(np.max(steps)),
        "above_8_steps": int(np.count_nonzero(steps > 8)),
        "sign_flips": int(np.count_nonzero(np.signbit(control) != np.signbit(candidate))),
        "control_argmax": int(control_order[0]),
        "candidate_argmax": int(candidate_order[0]),
        "winner_unchanged": bool(control_order[0] == candidate_order[0]),
        "top64_inside": int(len(set(control_order[:64].tolist()) & set(candidate_order[:64].tolist()))),
        "top64_count": 64,
        "median_rank_zero_based": float(np.median(leading)),
        "worst_rank_zero_based": int(np.max(leading)),
        "magnitude_ratio_p5": float(p5),
        "magnitude_ratio_p95": float(p95),
        "magnitude_ratio_spread": float(p95 / p5),
    }
    result["gate_pass"] = bool(
        result["mean_bfloat16_steps"] <= 1.1
        and result["worst_bfloat16_steps"] <= 9
        and result["winner_unchanged"]
        and result["above_8_steps"] == 0
    )
    result["hard_gate"] = "winner_unchanged+zero_above8+mean_worst_tolerance"
    result["containment_and_ratio_are_reported_evidence"] = True
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("R198-CHUNKED-BOARD " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
