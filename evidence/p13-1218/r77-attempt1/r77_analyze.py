#!/usr/bin/env python3
"""R77 fits-face fix-build gate analyzer."""

import json
import sys
from pathlib import Path

import r72_g4_analyze as g4

FACES = ("gemma-4-e4b", "nemotron-e4b", "qwen35-4b", "llama32-3b")
REFERENCE_TOK_S = {
    "gemma-4-e4b": 3907.8,
    "nemotron-e4b": 4534.2,
    "qwen35-4b": 3968.2,
    "llama32-3b": 8448.6,
}
g4.REFERENCE_TOK_S.update(REFERENCE_TOK_S)
SHAPE_MIN_MS = 152.4
SHAPE_MAX_MS = 157.8


def shape_control(root):
    try:
        arm = g4.analyze_arm(root, "phi4-mini", "board")
        median = arm["wall"]["median_ms"]
        complete = (
            arm["process_count"] == 2 and not arm["errors"] and median is not None
        )
        passed = complete and SHAPE_MIN_MS <= median <= SHAPE_MAX_MS
        result = {
            "status": "SHAPE_PASS" if passed else "SHAPE_NON_GRADED",
            "median_ms": median,
            "median_min_ms": SHAPE_MIN_MS,
            "median_max_ms": SHAPE_MAX_MS,
            "process_count": arm["process_count"],
            "errors": arm["errors"],
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "SHAPE_NON_GRADED",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        return 1


def full(root):
    result = {
        "battery": "R77",
        "wall_scored": False,
        "speed_sentence": "NONE",
        "processes_per_arm": 2,
        "reps_per_process": 10,
        "shape_gate": {"median_min_ms": SHAPE_MIN_MS, "median_max_ms": SHAPE_MAX_MS},
        "faces": {},
        "errors": [],
    }
    shape_arm = g4.analyze_arm(root, "phi4-mini", "board")
    shape_median = shape_arm["wall"]["median_ms"]
    shape_pass = (
        shape_arm["process_count"] == 2
        and not shape_arm["errors"]
        and shape_median is not None
        and SHAPE_MIN_MS <= shape_median <= SHAPE_MAX_MS
    )
    result["shape_gate"].update(
        {
            "status": "PASS" if shape_pass else "FAIL",
            "median_ms": shape_median,
            "process_count": shape_arm["process_count"],
            "errors": shape_arm["errors"],
        }
    )
    candidate_allocation_failures = 0
    complete = shape_pass
    fits_80_green = True
    for face in FACES:
        try:
            arm = g4.analyze_arm(root, face, "candidate")
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"{face}: {type(exc).__name__}: {exc}")
            complete = False
            fits_80_green = False
            continue
        bars = arm["bars"]
        median = arm["wall"]["median_ms"]
        prompt_tokens = arm.get("prompt_tokens")
        reference = REFERENCE_TOK_S[face]
        tok_s = (
            prompt_tokens / median * 1000
            if isinstance(prompt_tokens, int) and median
            else None
        )
        percent = tok_s / reference * 100 if tok_s else None
        arm["gate_80_verdict"] = (
            "MET_80"
            if bars.get("minimum_verdict") == "MEETS_MINIMUM"
            else "DOES-NOT-MEET_80"
        )
        arm["tok_s"] = tok_s
        arm["percent_of_reference_pin"] = percent
        result["faces"][face] = {"arm": arm}
        candidate_allocation_failures += arm["failed_reps"] + arm["failed_processes"]
        arm_complete = (
            arm["process_count"] == 2 and not arm["errors"] and median is not None
        )
        complete = complete and arm_complete
        fits_80_green = fits_80_green and arm["gate_80_verdict"] == "MET_80"
    result["candidate_allocation_failures"] = candidate_allocation_failures
    result["fits_faces_80_gate_green"] = fits_80_green
    if not shape_pass:
        status = "SHAPE_NON_GRADED"
    elif complete and candidate_allocation_failures == 0:
        status = "R77_BATTERY_COMPLETE"
    else:
        status = "R77_PARTIAL"
    result["status"] = status
    (root / "r77-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R77 fits-face fix-build terminal",
        "",
        f"STATUS: {status}. Shape control median={shape_median} ms; gate={SHAPE_MIN_MS}-{SHAPE_MAX_MS} ms.",
    ]
    for face, face_result in result["faces"].items():
        arm = face_result["arm"]
        bars = arm["bars"]
        wall = arm["wall"]
        lines.append(
            f"- {face}: {bars.get('reference_verdict')} / {arm['gate_80_verdict']} - median {wall['median_ms']} ms, "
            f"spread {wall['spread_ms']} ms, failed processes {arm['failed_processes_over_processes']}, "
            f"failed reps {arm['failed_reps_over_total_reps']}, tok/s {arm['tok_s']}, "
            f"percent of reference {arm['percent_of_reference_pin']}."
        )
    lines.extend(
        [
            "",
            "Pooled steady-wall median is the gate reduction. Matched-position means remain in r77-results.json as context.",
            "No decode, PR, merge, answer-key, precision, or anchor claim.",
        ]
    )
    (root / "terminal.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "shape_gate": result["shape_gate"],
                "fits_faces_80_gate_green": fits_80_green,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if status == "R77_BATTERY_COMPLETE" else 1


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("shape", "full"):
        raise SystemExit("usage: r77_analyze.py shape ROOT | full ROOT")
    root = Path(sys.argv[2])
    try:
        return shape_control(root) if sys.argv[1] == "shape" else full(root)
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "status": "ANALYZER_ERROR",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
