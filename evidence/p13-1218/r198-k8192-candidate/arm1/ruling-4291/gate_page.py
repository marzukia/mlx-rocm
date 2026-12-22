#!/usr/bin/env python3
"""Recompute the RULING 4291 pin-off gate page from stored logits arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "raw/results"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    control = np.load(RAW / "logits_01-control.npy", allow_pickle=False).astype(np.float64).ravel()
    candidate = np.load(RAW / "logits_02-pin-off.npy", allow_pickle=False).astype(np.float64).ravel()
    secondary = np.load(RAW / "logits_03-pin-off.npy", allow_pickle=False).astype(np.float64).ravel()
    if control.shape != candidate.shape or control.size != 200064:
        raise RuntimeError("unexpected logits shape")
    delta = np.abs(control - candidate)
    magnitude = np.abs(control)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    steps = relative * 256.0
    control_order = np.argsort(-control, kind="stable")
    candidate_order = np.argsort(-candidate, kind="stable")
    ranks = np.empty(candidate.size, dtype=np.int64)
    ranks[candidate_order] = np.arange(candidate.size)
    leading_ranks = ranks[control_order[:64]]
    ratio = np.divide(candidate, control, out=np.full_like(candidate, np.nan), where=control != 0)
    p5, p95 = np.nanpercentile(ratio, [5, 95])
    result = {
        "status": "COMPUTED_FROM_STORED_ARRAYS",
        "ruling": "RULING 4291",
        "array_description": "one output step across 200064 vocabulary slots; never per-position",
        "array_shape": list(control.shape),
        "array_elements": int(control.size),
        "rank_convention": "zero-based ranks; random baseline is the median of 0..N-1",
        "random_rank_baseline": float((control.size - 1) / 2),
        "score_delta": {
            "changed_elements": int(np.count_nonzero(delta > 0)),
            "total_elements": int(delta.size),
            "mean_bfloat16_steps": float(np.mean(steps)),
            "worst_bfloat16_steps": float(np.max(steps)),
            "above_8_steps": int(np.count_nonzero(steps > 8)),
            "sign_flips": int(np.count_nonzero(np.signbit(control) != np.signbit(candidate))),
        },
        "winner": {"control_argmax": int(control_order[0]), "candidate_argmax": int(candidate_order[0]), "unchanged": bool(control_order[0] == candidate_order[0])},
        "rank_distribution": {
            "control_top64_inside_candidate_top64": int(len(set(control_order[:64].tolist()) & set(candidate_order[:64].tolist()))),
            "control_top64_count": 64,
            "median_rank_zero_based": float(np.median(leading_ranks)),
            "worst_rank_zero_based": int(np.max(leading_ranks)),
            "random_rank_baseline": float((control.size - 1) / 2),
        },
        "magnitude_ratio_band": {"p5": float(p5), "p95": float(p95), "spread_ratio": float(p95 / p5)},
        "secondary_pin_off_array_identical": bool(np.array_equal(candidate, secondary)),
        "source_sha256": {name: sha(RAW / name) for name in ("logits_01-control.npy", "logits_02-pin-off.npy", "logits_03-pin-off.npy")},
        "note": "The RULING 4290 matrix bar separately requires all 64 leading positions; this page does not relabel the pin-off result as a matrix pass.",
    }
    write_json(HERE / "analysis.json", result)
    d = result["score_delta"]
    w = result["winner"]
    r = result["rank_distribution"]
    b = result["magnitude_ratio_band"]
    lines = [
        "# RULING 4291 pin-off gate page",
        "",
        "STATUS=COMPUTED_FROM_STORED_ARRAYS; CARD=ZERO; BUILD=ZERO; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        f"ARRAYS={result['array_description']}; ELEMENTS={result['array_elements']}.",
        f"CHANGED={d['changed_elements']}/{d['total_elements']}; MEAN_BF16_STEPS={d['mean_bfloat16_steps']}; WORST_BF16_STEPS={d['worst_bfloat16_steps']}; ABOVE_8={d['above_8_steps']}; SIGN_FLIPS={d['sign_flips']}.",
        f"ARGMAX_CONTROL={w['control_argmax']}; ARGMAX_CANDIDATE={w['candidate_argmax']}; UNCHANGED={w['unchanged']}.",
        f"TOP64_INSIDE={r['control_top64_inside_candidate_top64']}/64; MEDIAN_RANK_ZERO_BASED={r['median_rank_zero_based']}; WORST_RANK_ZERO_BASED={r['worst_rank_zero_based']}; RANDOM_RANK_BASELINE={r['random_rank_baseline']}.",
        f"MAGNITUDE_RATIO_P5={b['p5']}; P95={b['p95']}; SPREAD_RATIO={b['spread_ratio']}.",
        f"SECONDARY_PIN_OFF_ARRAY_IDENTICAL={result['secondary_pin_off_array_identical']}.",
        "NOTE=The RULING 4290 matrix bar separately requires all 64 leading positions; this page does not relabel the pin-off result as a matrix pass.",
        "SCOPE=read=COMPLETE; card=ZERO; build=ZERO; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED.",
    ]
    (HERE / "GATE-PAGE.md").write_text("\n".join(lines) + "\n")
    (HERE / "PROVENANCE.md").write_text("""# Pin-off gate-page provenance

SOURCE_ARRAYS=arm1/raw/results/logits_01-control.npy, logits_02-pin-off.npy, and logits_03-pin-off.npy; the two pin-off arrays are byte-identical.
GENERATOR=arm1/ruling-4291/gate_page.py; OUTPUT=analysis.json and GATE-PAGE.md in this directory.
RANK_BASELINE=zero-based median of 0..200063, equal to 100031.5; rank figures are zero-based and are labelled as medians or extrema.
ARRAY_SCOPE=one output step across 200064 vocabulary slots, never per-position. Git authorship is unchanged; no build, card, PR, merge, anchor change, board relabel, decode, or vLLM operation.
""")
    print(f"R198_GATE_PAGE=COMPUTED changed={d['changed_elements']} mean_steps={d['mean_bfloat16_steps']:.10f} worst_steps={d['worst_bfloat16_steps']:.10f} top64={r['control_top64_inside_candidate_top64']}")


if __name__ == "__main__":
    main()
