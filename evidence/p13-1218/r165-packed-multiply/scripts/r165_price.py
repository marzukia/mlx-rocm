#!/usr/bin/env python3
"""Recompute the R165 price from the preserved R153 analysis."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R153 = ROOT.parent / "r153-attention" / "r153-analysis.json"
source = json.loads(R153.read_text())
gate = source["class_gate"]
control = gate["control_matrix_ms_per_pass"]
candidate = gate["candidate_matrix_ms_per_pass"]
excess = 22.36
result = {
    "status": "R165_NO_CARD_PRICE_BANKED",
    "member": "packed-multiply-at-prefill-rows",
    "shape": {"prompt_tokens": 978, "Mrun": 977, "row_blocks": (977 + 63) // 64},
    "quoted_matrix_class_excess_ms": excess,
    "r153": {
        "staging_launches_control_to_candidate": [277, 24],
        "dense_cijk_launches_control_to_candidate": [375, 0],
        "control_matrix_ms_per_pass": control,
        "candidate_matrix_ms_per_pass": candidate,
        "matrix_launch_count_per_pass": 125,
        "candidate_over_control_ratio": candidate / control,
        "candidate_increase_ms_per_pass": candidate - control,
        "target_matrix_ms_per_pass": control - excess,
        "candidate_above_target_ms": candidate - (control - excess),
        "exactness_status": "EXACTNESS_BLOCKED_C13",
        "wall_status": "BASELINE_REGRESSION",
    },
    "missing": [
        "A same-wheel, same-session, unprofiled-vs-unprofiled bit-exact legal packed-row MMA build.",
        "An isolated DRAM-traffic or instruction-level measurement that separates repeated unpack cost from WMMA tile cost.",
    ],
    "prediction": {
        "required_matrix_ms_per_pass_max": control - excess,
        "required_stream_sha": "3cb65cad26f0a517",
        "required_logits_sha256": "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4",
        "required_staging_launches": 24,
        "required_dense_cijk_launches": 0,
    },
}
(ROOT / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result["r153"], sort_keys=True))
