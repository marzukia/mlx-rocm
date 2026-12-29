#!/usr/bin/env python3
"""Validate and summarize the Round 31b seven-arm prompt-length run."""

import itertools
import json
import os
import statistics
import sys
from pathlib import Path

EXPECTED_SO = "7f741814096164ab1883328c11882965"
EXPECTED_ARMS = [380, 400, 420, 440, 460, 470, 480]
SLOW_MS = 250.0
ARM_TOLERANCE = 20


def load(path):
    return json.loads(Path(path).read_text())


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r31b_analyze.py RAW_DIR")
    raw = Path(sys.argv[1])
    payload = load(raw / "probe.json")
    problems = []
    if not payload.get("complete"):
        problems.append("probe incomplete")
    if payload.get("pin_env") != "default":
        problems.append("pin is not default")
    if payload.get("wheel_so_md5") != EXPECTED_SO:
        problems.append("wheel mismatch")
    rounds = payload.get("rounds", [])
    if len(rounds) != 3:
        problems.append("expected three rounds")
    prompts = payload.get("arm_prompts", [])
    if [p.get("N") for p in prompts] != EXPECTED_ARMS:
        problems.append("arm list mismatch")
    expected_sha = {p["N"]: p["prompt_sha256"] for p in prompts}
    records_by_n = {n: [] for n in EXPECTED_ARMS}
    for round_index, entry in enumerate(rounds, 1):
        records = entry.get("arms", [])
        if len(records) != 14:
            problems.append("round %d has %d records" % (round_index, len(records)))  # noqa: UP031
        for rec in records:
            n = rec.get("N")
            if n not in records_by_n:
                problems.append(f"unexpected arm {n}")
                continue
            if rec.get("error"):
                problems.append("arm %s round %d has an error" % (n, round_index))  # noqa: UP031
            if rec.get("prompt_sha256") != expected_sha[n]:
                problems.append(f"prompt SHA mismatch at arm {n}")
            if "wall_ms" not in rec:
                problems.append(f"missing wall at arm {n}")
                continue
            records_by_n[n].append(rec)
    if problems:
        result = {"status": "INSTRUMENT_VOID", "errors": problems}
        (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        (raw / "terminal.md").write_text(
            "# ROUND 31b terminal\n\nINSTRUMENT_VOID: " + "; ".join(problems) + "\n"
        )
        return 2
    arms = []
    for n in EXPECTED_ARMS:
        records = records_by_n[n]
        walls = [r["wall_ms"] for r in records]
        active = [r.get("active_before_bytes", 0) for r in records]
        relative = (max(active) - min(active)) / max(1, min(active))
        arms.append(
            {
                "N": n,
                "n": len(walls),
                "median_ms": statistics.median(walls),
                "spread_ms": max(walls) - min(walls),
                "walls_ms": walls,
                "evictions": [r.get("evictions", 0) for r in records],
                "active_before_relative_range": relative,
                "state_diverged": relative > 0.05,
            }
        )
    anchors = []
    anchor_path = os.environ.get("R31B_ANCHORS")
    if anchor_path and Path(anchor_path).exists():
        anchor_data = load(anchor_path)
        for arm in anchor_data.get("arms", []):
            if arm.get("N") in (366, 488, 490, 610, 732, 977, 978):
                anchors.append(
                    {
                        "N": arm["N"],
                        "median_ms": arm["median_ms"],
                        "source": "banked r30b",
                    }
                )
    combined = sorted(
        [{"N": a["N"], "median_ms": a["median_ms"], "source": "r31b"} for a in arms]
        + anchors,
        key=lambda a: a["N"],
    )
    slow = [a for a in combined if a["median_ms"] >= SLOW_MS]
    fast = [a for a in combined if a["median_ms"] < SLOW_MS]
    transitions = []
    for left, right in itertools.pairwise(combined):
        if (left["median_ms"] < SLOW_MS) != (right["median_ms"] < SLOW_MS):
            transitions.append(
                {
                    "from_N": left["N"],
                    "to_N": right["N"],
                    "from_ms": left["median_ms"],
                    "to_ms": right["median_ms"],
                }
            )
    prediction_match = False
    if slow and fast and len(slow) >= 2:
        first_slow = slow[0]["N"]
        last_slow = slow[-1]["N"]
        prediction_match = (
            abs(first_slow - 367) <= ARM_TOLERANCE
            and abs(last_slow - 490) <= ARM_TOLERANCE
        )
        prediction_match = prediction_match and all(367 <= a["N"] <= 490 for a in slow)
    status = "MECHANISM_CONFIRMED" if prediction_match else "UNNAMED"
    result = {
        "status": status,
        "slow_threshold_ms": SLOW_MS,
        "arm_tolerance_tokens": ARM_TOLERANCE,
        "prediction": {"below": 367, "slow": [367, 490], "above": 490},
        "prediction_match": prediction_match,
        "arms": arms,
        "banked_anchors": anchors,
        "transitions": transitions,
        "state_diverged": any(a["state_diverged"] for a in arms),
        "provenance": {
            "wheel_so_md5": payload.get("wheel_so_md5"),
            "pin_env": payload.get("pin_env"),
            "full_prompt_sha256": payload.get("full_prompt_sha256"),
        },
    }
    (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# ROUND 31b terminal",
        "",
        "Provenance: wheel_so_md5={}; pin=default; full_prompt_sha256={}; arms=7; reps=42; rounds=3.".format(
            payload.get("wheel_so_md5"), payload.get("full_prompt_sha256")
        ),
        f"READ: {status}; slow threshold={SLOW_MS} ms; arm tolerance={ARM_TOLERANCE} tokens.",
    ]
    for arm in arms:
        lines.append(
            "ARM N=%d n=%d median_ms=%.6f spread_ms=%.6f evictions=%s state_diverged=%s."  # noqa: UP031
            % (
                arm["N"],
                arm["n"],
                arm["median_ms"],
                arm["spread_ms"],
                arm["evictions"],
                arm["state_diverged"],
            )
        )
    lines.append("TRANSITIONS " + json.dumps(transitions, separators=(",", ":")))
    lines.append(
        "No anchor percentage is computed here; Cloudy computes percentages against the frozen pins."
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
