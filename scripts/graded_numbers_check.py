#!/usr/bin/env python3
"""Canonical graded-number checker (mlx-rocm lane).

Ordered by the operator 2026-12-24 (msgId 1585456381341868174): "Fix the fucking
number in the record, harden the build and chart png me so we don't slip back
again". This is the harden half: one file holds the graded numbers, and this
script refuses to pass when a printed percentage does not follow from the wall
and the frozen anchor, or when a row is missing the fields that make a number
gradeable.

Exit codes are read from this script itself, never from a pipe:
  0 = every row consistent
  1 = at least one row failed (each failure printed)
  2 = the graded-numbers file or the anchor table could not be read

Usage: python3 scripts/graded_numbers_check.py [path/to/GRADED-NUMBERS.md]
"""

import json
import os
import sys

GRADED = sys.argv[1] if len(sys.argv) > 1 else "evidence/p13-1218/GRADED-NUMBERS.md"
ANCHORS = "harness/pins/llama-anchors-9070xt-1209.json"

# A row must carry all of these, or the number is not gradeable.
REQUIRED = [
    "face",
    "state",
    "region",
    "wall_ms",
    "prompt_tokens",
    "anchor_key",
    "pct_of_anchor",
    "session",
    "yardstick_delta_ms",
    "spread_ms",
    "wheel",
    "pr_ships",
    "bank",
]

TOL_PCT = 0.01  # printed percentage must match the recomputation to 0.01 pt

# Reproduction bands are STATE-specific, not one number for the whole board: the
# line-present state scatters more because the release call re-grows the allocator
# pool every repetition. Measured this wave: PRESENT 4.03 ms, REMOVED 2.11 ms
# (between-process medians, R270/R278/R279 banks).
SPREAD_BAND_MS = {"PRESENT": 4.03, "REMOVED": 2.11}
STATE_ALIASES = {"PRESENT": "PRESENT", "REMOVED": "REMOVED", "ON": "PRESENT", "OFF": "REMOVED"}


def fail(msg, fails):
    fails.append(msg)
    print("FAIL " + msg)


def main():
    fails = []
    if not os.path.exists(GRADED):
        print("FAIL graded-numbers file not found: " + GRADED)
        return 2
    try:
        anchors = json.load(open(ANCHORS))["rows"]
    except Exception as exc:  # noqa: BLE001
        print("FAIL anchor table unreadable at %s: %s" % (ANCHORS, exc))
        return 2
    rates = {}
    for row in anchors:
        rates[row["model"].lower()] = float(row["prefill_tok_s"])

    text = open(GRADED, encoding="utf-8").read()
    n_rows = 0
    for line in text.splitlines():
        if not line.startswith("| ROW "):
            continue
        fields = {}
        cells = line.strip().strip("|").split("|")
        head = cells[0].strip()
        if head.startswith("ROW"):
            fields["ROW"] = head.split(None, 1)[1] if " " in head else "?"
        for chunk in cells[1:]:
            chunk = chunk.strip()
            if "=" in chunk:
                k, v = chunk.split("=", 1)
                fields[k.strip()] = v.strip()
        n_rows += 1
        tag = fields.get("ROW", "?")
        for key in REQUIRED:
            if not fields.get(key):
                fail("row %s is missing the %s field" % (tag, key), fails)
        bank = fields.get("bank", "")
        if bank and not os.path.exists(bank):
            fail("row %s names a bank path that does not exist: %s" % (tag, bank), fails)
        try:
            wall = float(fields["wall_ms"])
            tokens = int(fields["prompt_tokens"])
            printed = float(fields["pct_of_anchor"])
            yd = float(fields["yardstick_delta_ms"])
            spread = float(fields["spread_ms"])
        except Exception as exc:  # noqa: BLE001
            fail("row %s has a non-numeric wall/tokens/pct/yardstick/spread: %s" % (tag, exc), fails)
            continue
        key = fields.get("anchor_key", "").lower()
        rate = None
        for name, val in rates.items():
            if key and key in name:
                rate = val
                break
        if rate is None:
            fail("row %s anchor_key %r matches no row in the frozen anchor table" % (tag, key), fails)
            continue
        ours = tokens / (wall / 1000.0)
        recomputed = 100.0 * ours / rate
        if abs(recomputed - printed) > TOL_PCT:
            fail(
                "row %s prints %.2f per cent but the wall and anchor give %.2f per cent (off %.2f pt)"
                % (tag, printed, recomputed, abs(recomputed - printed)),
                fails,
            )
        state_raw = fields.get("state", "")
        band_state = STATE_ALIASES.get(state_raw.upper())
        if band_state is None:
            fail(
                "row %s state=%r is not PRESENT or REMOVED, so the reproduction band is undefined for it"
                % (tag, state_raw),
                fails,
            )
            band_state = "PRESENT"
        if abs(yd) > 1.5:
            fail(
                "row %s yardstick delta %.3f ms is outside the 1.5 ms session-validity band; its percentage may not be quoted as a gate verdict"
                % (tag, yd),
                fails,
            )
        band = SPREAD_BAND_MS[band_state]
        if spread > band:
            fail(
                "row %s between-process spread %.3f ms exceeds the %.2f ms reproduction band for state %s; the face is UNRESOLVED, not a verdict"
                % (tag, spread, band, band_state),
                fails,
            )
    if n_rows == 0:
        print("FAIL no ROW lines found in " + GRADED)
        return 1
    if fails:
        print("RESULT %d rows checked, %d failures" % (n_rows, len(fails)))
        return 1
    print("RESULT %d rows checked, 0 failures; every percentage recomputed from the frozen anchor table" % n_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
