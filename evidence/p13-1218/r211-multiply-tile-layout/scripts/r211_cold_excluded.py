#!/usr/bin/env python3
"""Recompute R211 cold-excluded paired statistics from banked raw walls."""
import json
import math
import statistics
import sys
from pathlib import Path

BAR_MS = 4.6


def arm_stats(root, label):
    data = json.loads((root / f"{label}.json").read_text())
    walls = [r["wall_ms"] for r in data["reps"] if not r.get("error")]
    def one(values):
        median = statistics.median(values)
        se = 1.2533 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        return {"count": len(values), "walls_ms": values, "median_ms": median, "median_se_approx_ms": se}
    return {"all": one(walls), "cold_excluded": one(walls[1:])}


def pair(root, control, candidate):
    control_stats = arm_stats(root, control)
    candidate_stats = arm_stats(root, candidate)
    control_cold = control_stats["cold_excluded"]
    candidate_cold = candidate_stats["cold_excluded"]
    gain = control_cold["median_ms"] - candidate_cold["median_ms"]
    se = math.sqrt(control_cold["median_se_approx_ms"] ** 2 + candidate_cold["median_se_approx_ms"] ** 2)
    distance = abs(gain - BAR_MS)
    verdict = "INCONCLUSIVE" if distance <= 3 * se else ("BAR_MET" if gain >= BAR_MS else "BRANCH_ITEM_NOT_PR")
    return {
        "control": control, "candidate": candidate,
        "control_cold_excluded": control_cold, "candidate_cold_excluded": candidate_cold,
        "paired_gain_ms": gain, "median_se_difference_approx_ms": se,
        "distance_to_bar_ms": distance, "three_se_threshold_ms": 3 * se, "verdict": verdict,
        "cold_inclusive_sensitivity": {
            "control_median_ms": control_stats["all"]["median_ms"],
            "candidate_median_ms": candidate_stats["all"]["median_ms"],
            "paired_gain_ms": control_stats["all"]["median_ms"] - candidate_stats["all"]["median_ms"],
        },
    }


def main():
    root = Path(sys.argv[1])
    original = json.loads((root / "decision.json").read_text())
    result = {
        "status": "COMPLETE",
        "basis": "cold_excluded_repetitions_1_through_4; first cold repetition retained in raw walls",
        "accuracy_pass": original["accuracy_pass"], "memory_parity_pass": original["memory_parity_pass"],
        "bar_ms": BAR_MS,
        "round1": pair(root, "01-control-off", "02-candidate-on"),
        "round2": pair(root, "04-control-off", "03-candidate-on"),
        "cold_inclusive_original_verdict": original["verdict"],
        "no_speed_sentence": True, "decode": "FROZEN", "pr": "UNCHANGED", "anchor": "UNCHANGED",
    }
    (root / "decision-cold-excluded.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    lines = [
        "# R211 cold-excluded analysis", "",
        f"STATUS=COMPLETE; ACCURACY_PASS={str(result['accuracy_pass']).lower()}; MEMORY_PARITY_PASS={str(result['memory_parity_pass']).lower()}; BASIS=COLD_EXCLUDED_REPS_1_THROUGH_4.", "",
    ]
    for name in ("round1", "round2"):
        item = result[name]
        lines.append(f"{name}: control={item['control']} candidate={item['candidate']} paired_gain_ms={item['paired_gain_ms']:.9f}; median_se_difference_approx_ms={item['median_se_difference_approx_ms']:.9f}; distance_to_bar_ms={item['distance_to_bar_ms']:.9f}; three_se_threshold_ms={item['three_se_threshold_ms']:.9f}; verdict={item['verdict']}.")
        lines.append(f"  control_walls_ms={json.dumps(item['control_cold_excluded']['walls_ms'])}; candidate_walls_ms={json.dumps(item['candidate_cold_excluded']['walls_ms'])}.")
    lines += [
        "", f"COLD_INCLUSIVE_SENSITIVITY_VERDICT={result['cold_inclusive_original_verdict']}; raw first-repetition walls remain banked.",
        "NO_SPEED_SENTENCE; Cloudy computes percentages. DECODE=FROZEN; PR=UNCHANGED; ANCHOR=UNCHANGED.",
    ]
    (root / "ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"round1": result["round1"]["verdict"], "round2": result["round2"]["verdict"]}, sort_keys=True))


if __name__ == "__main__":
    main()
