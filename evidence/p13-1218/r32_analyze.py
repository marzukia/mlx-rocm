#!/usr/bin/env python3
"""Validate and summarize the Round 32 phi4-mini production-regime run."""

import json
import statistics
import sys
from pathlib import Path

EXPECTED_SO = "7f741814096164ab1883328c11882965"
EXPECTED_FULL_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_ARMS = [420, 500, 978]
EXPECTED_ORDERS = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
ANCHOR_REFERENCE_MS = 155.2205
ANCHOR_GATE_MS = 5.45


def load(path):
    return json.loads(Path(path).read_text())


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r32_analyze.py RAW_DIR")
    raw = Path(sys.argv[1])
    payload = load(raw / "probe.json")
    problems = []
    if not payload.get("complete"):
        problems.append("probe incomplete")
    if payload.get("session_stopped"):
        problems.append("session stopped before completion")
    if payload.get("pin_env") != "default":
        problems.append("pin is not default")
    if payload.get("wheel_so_md5") != EXPECTED_SO:
        problems.append("wheel mismatch")
    if payload.get("full_prompt_sha256") != EXPECTED_FULL_SHA:
        problems.append("full prompt SHA mismatch")
    if not payload.get("output_gate", {}).get("match"):
        problems.append("output pin mismatch")
    prompts = payload.get("arm_prompts", [])
    if [p.get("N") for p in prompts] != EXPECTED_ARMS:
        problems.append("arm list mismatch")
    expected_sha = {p["N"]: p["prompt_sha256"] for p in prompts}
    rounds = payload.get("rounds", [])
    if len(rounds) != 3:
        problems.append("expected three rounds")
    records_by_n = {n: [] for n in EXPECTED_ARMS}
    for round_index, entry in enumerate(rounds, 1):
        if entry.get("order") != EXPECTED_ORDERS[round_index - 1]:
            problems.append("round %d order is not rotated as registered" % round_index)
        records = entry.get("arms", [])
        if len(records) != 6:
            problems.append("round %d has %d records" % (round_index, len(records)))
        for rec in records:
            n = rec.get("N")
            if n not in records_by_n:
                problems.append("unexpected arm %s" % n)
                continue
            if rec.get("error"):
                problems.append("arm %s round %d has an error" % (n, round_index))
            if rec.get("prompt_sha256") != expected_sha.get(n):
                problems.append("prompt SHA mismatch at arm %s" % n)
            if "wall_ms" not in rec:
                problems.append("missing wall at arm %s" % n)
                continue
            records_by_n[n].append(rec)
    warmup = payload.get("warmup", [])
    if len(warmup) != 3 or any("error" in rec for rec in warmup):
        problems.append("warmup is incomplete or errored")
    if problems:
        result = {"status": "INSTRUMENT_VOID", "errors": problems}
        (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        (raw / "terminal.md").write_text(
            "# ROUND 32 terminal\n\nINSTRUMENT_VOID: " + "; ".join(problems) + "\n"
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
    by_n = {a["N"]: a for a in arms}
    anchor_ms = by_n[978]["median_ms"]
    anchor_delta_ms = anchor_ms - ANCHOR_REFERENCE_MS
    anchor_gate_pass = abs(anchor_delta_ms) <= ANCHOR_GATE_MS
    ratio = by_n[420]["median_ms"] / anchor_ms
    if not anchor_gate_pass:
        status = "CONTAMINATED"
    elif ratio <= 0.70:
        status = "BAND_COSTS_REAL_USERS"
    elif ratio >= 0.90:
        status = "BAND_CLAIM_DROPPED"
    else:
        status = "UNNAMED"
    result = {
        "status": status,
        "anchor_reference_ms": ANCHOR_REFERENCE_MS,
        "anchor_gate_ms": ANCHOR_GATE_MS,
        "anchor_median_ms": anchor_ms,
        "anchor_delta_ms": anchor_delta_ms,
        "anchor_gate_pass": anchor_gate_pass,
        "ratio_420_over_978": ratio,
        "arms": arms,
        "state_diverged": any(a["state_diverged"] for a in arms),
        "provenance": {
            "wheel_so_md5": payload.get("wheel_so_md5"),
            "pin_env": payload.get("pin_env"),
            "full_prompt_sha256": payload.get("full_prompt_sha256"),
            "output_gate_match": payload.get("output_gate", {}).get("match"),
        },
    }
    (raw / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# ROUND 32 terminal",
        "",
        "Provenance: wheel_so_md5=%s; pin=default; full_prompt_sha256=%s; arms=420,500,978; reps=6 per arm; rounds=3; rotated order=registered."
        % (payload.get("wheel_so_md5"), payload.get("full_prompt_sha256")),
        "T978_GATE reference_ms=%.4f measured_median_ms=%.6f delta_ms=%.6f gate_ms=%.2f pass=%s."
        % (
            ANCHOR_REFERENCE_MS,
            anchor_ms,
            anchor_delta_ms,
            ANCHOR_GATE_MS,
            anchor_gate_pass,
        ),
        "READ: %s; ratio_420_over_978=%.6f; anchor_gate_pass=%s."
        % (status, ratio, anchor_gate_pass),
    ]
    for arm in arms:
        lines.append(
            "ARM N=%d n=%d median_ms=%.6f spread_ms=%.6f evictions=%s state_diverged=%s."
            % (
                arm["N"],
                arm["n"],
                arm["median_ms"],
                arm["spread_ms"],
                arm["evictions"],
                arm["state_diverged"],
            )
        )
    lines.append(
        "No anchor percentage is computed here; Cloudy computes percentages against the frozen pins."
    )
    (raw / "terminal.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
