#!/usr/bin/env python3
"""Write a round analysis with an explicit wheel-named control baseline gate."""

import argparse
import json
import statistics
from pathlib import Path

ACCEPTED_SET_WHEEL = "7f741814096164ab1883328c11882965"
ACCEPTED_SET_MIN_MS = 152.378
ACCEPTED_SET_MAX_MS = 157.832
WHEEL_NAMES = {
    "7f741814": ACCEPTED_SET_WHEEL,
    "3c4975f2": "3c4975f2878b4c9d4e5cfd0b78f4a7b8",
    "d673edea": "d673edeaeae294fa9144e516dd30063d",
}


def load(path):
    return json.loads(Path(path).read_text())


def walls(payload):
    steady = payload.get("steady") or {}
    if steady.get("walls_ms"):
        return steady["walls_ms"]
    return [
        rep["wall_ms"]
        for rep in payload.get("reps", [])
        if not rep.get("cold") and "error" not in rep
    ]


def arm(payload):
    values = walls(payload)
    return {
        "wheel_so_md5": payload.get("wheel_so_md5"),
        "repo_head": payload.get("repo_head"),
        "valid": payload.get("valid"),
        "complete": payload.get("complete"),
        "steady_n": len(values),
        "median_ms": statistics.median(values) if values else None,
        "walls_ms": values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    control = arm(load(root / args.results_dir / f"{args.control}.json"))
    candidate = arm(load(root / args.results_dir / f"{args.candidate}.json"))
    if control["wheel_so_md5"] != args.wheel or candidate["wheel_so_md5"] != args.wheel:
        raise SystemExit("wheel mismatch between CLI and result provenance")
    applies = args.wheel == ACCEPTED_SET_WHEEL
    within = None
    baseline_pass = "NOT_RUN_NO_ACCEPTED_SET_FOR_WHEEL"
    if applies and control["median_ms"] is not None:
        within = ACCEPTED_SET_MIN_MS <= control["median_ms"] <= ACCEPTED_SET_MAX_MS
        baseline_pass = within
    baseline_sets = {
        ACCEPTED_SET_WHEEL: {
            "applies": True,
            "min_ms": ACCEPTED_SET_MIN_MS,
            "max_ms": ACCEPTED_SET_MAX_MS,
        },
        WHEEL_NAMES["3c4975f2"]: {
            "applies": False,
            "reason": "NO_ACCEPTED_SET_FOR_THIS_WHEEL",
        },
        WHEEL_NAMES["d673edea"]: {
            "applies": False,
            "reason": "NO_ACCEPTED_SET_FOR_THIS_WHEEL",
        },
    }
    result = {
        "control": control,
        "candidate": candidate,
        "candidate_saved_ms": (
            control["median_ms"] - candidate["median_ms"]
            if control["median_ms"] is not None and candidate["median_ms"] is not None
            else None
        ),
        "baseline_sets": baseline_sets,
        "baseline_gate": {
            "accepted_set_wheel": ACCEPTED_SET_WHEEL,
            "accepted_set_min_ms": ACCEPTED_SET_MIN_MS,
            "accepted_set_max_ms": ACCEPTED_SET_MAX_MS,
            "applies_to_control_wheel": applies,
            "within_accepted_set": within,
            "baseline_gate_pass": baseline_pass,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "control_wheel": args.wheel,
                "within_accepted_set": within,
                "baseline_gate_pass": baseline_pass,
                "output": str(output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
