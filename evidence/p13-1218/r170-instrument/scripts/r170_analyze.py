#!/usr/bin/env python3
"""Write a round analysis with explicit wheel-named control baseline gates."""

import argparse
import json
import statistics
from pathlib import Path

ACCEPTED_SET_WHEEL = "7f741814096164ab1883328c11882965"
ACCEPTED_SET_MIN_MS = 152.378
ACCEPTED_SET_MAX_MS = 157.832
R168_FAMILY_WHEELS = {
    "3c4975f2878b4c9d4e5cfd0b78f4a7b8",
    "d673edeaeae294fa9144e516dd30063d",
}
R168_FAMILY_SET = {
    "accepted_set_wheel": "r168-family (3c4975f2, d673edeae)",
    "min_ms": 150.610740,
    "median_ms": 151.244800,
    "max_ms": 152.253067,
    "shipping_line_ms": 151.137750,
    "provenance_files": [
        "evidence/p13-1218/r162-build/paired/control.json",
        "evidence/p13-1218/r167-card/remote/results/round1-control.json",
        "evidence/p13-1218/r164-battery/main/results/phi4-mini.json",
        "evidence/p13-1218/r168-lds16k/remote/results/round2-control.json",
        "evidence/p13-1218/r167-card/remote/results/round2-control.json",
    ],
}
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


def baseline_for(wheel):
    if wheel == ACCEPTED_SET_WHEEL:
        return {
            "accepted_set_wheel": ACCEPTED_SET_WHEEL,
            "min_ms": ACCEPTED_SET_MIN_MS,
            "max_ms": ACCEPTED_SET_MAX_MS,
        }
    if wheel in R168_FAMILY_WHEELS:
        return R168_FAMILY_SET
    return None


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
    baseline = baseline_for(args.wheel)
    applies = baseline is not None
    within = None
    baseline_pass = "NOT_RUN_NO_ACCEPTED_SET_FOR_WHEEL"
    if applies and control["median_ms"] is not None:
        within = baseline["min_ms"] <= control["median_ms"] <= baseline["max_ms"]
        baseline_pass = within
    wheel_rejected = bool(applies and within is False)
    baseline_sets = {
        ACCEPTED_SET_WHEEL: {
            "applies": args.wheel == ACCEPTED_SET_WHEEL,
            "min_ms": ACCEPTED_SET_MIN_MS,
            "max_ms": ACCEPTED_SET_MAX_MS,
        },
        R168_FAMILY_SET["accepted_set_wheel"]: {
            "applies": args.wheel in R168_FAMILY_WHEELS,
            "wheels": sorted(R168_FAMILY_WHEELS),
            "min_ms": R168_FAMILY_SET["min_ms"],
            "median_ms": R168_FAMILY_SET["median_ms"],
            "max_ms": R168_FAMILY_SET["max_ms"],
            "shipping_line_ms": R168_FAMILY_SET["shipping_line_ms"],
            "provenance_files": R168_FAMILY_SET["provenance_files"],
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
            "accepted_set_wheel": (
                baseline["accepted_set_wheel"] if baseline else "NONE"
            ),
            "accepted_set_min_ms": baseline["min_ms"] if baseline else None,
            "accepted_set_median_ms": baseline.get("median_ms") if baseline else None,
            "accepted_set_max_ms": baseline["max_ms"] if baseline else None,
            "shipping_line_ms": baseline.get("shipping_line_ms") if baseline else None,
            "applies_to_control_wheel": applies,
            "within_accepted_set": within,
            "baseline_gate_pass": baseline_pass,
            "wheel_rejected": wheel_rejected,
            "candidate_gate": (
                "NOT_EVALUATED_WHEEL_REJECTED"
                if wheel_rejected
                else "EVALUATED"
                if applies
                else "NOT_RUN_NO_ACCEPTED_SET_FOR_WHEEL"
            ),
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
                "wheel_rejected": wheel_rejected,
                "output": str(output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
