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
import re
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
YARDSTICK_LIMIT_MS = 1.5
SPREAD_LIMIT_MS = 2.11
PUBLICATION_ROW_FIELDS = (
    "face",
    "release",
    "release_knob",
    "wheel_so_md5",
    "prompt_sha256",
    "prompt_tokens",
    "median_ms",
)
PERCENTAGE_RE = re.compile(r"%|\bpct(?:_of_anchor)?\b|\bper\s+cent\b|\bpercent\b", re.I)

# Reproduction bands are STATE-specific, not one number for the whole board: the
# line-present state scatters more because the release call re-grows the allocator
# pool every repetition. Measured this wave: PRESENT 4.03 ms, REMOVED 2.11 ms
# (between-process medians, R270/R278/R279 banks).
SPREAD_BAND_MS = {"PRESENT": 4.03, "REMOVED": 2.11}
STATE_ALIASES = {
    "PRESENT": "PRESENT",
    "REMOVED": "REMOVED",
    "ON": "PRESENT",
    "OFF": "REMOVED",
}


def fail(msg, fails):
    fails.append(msg)
    print("FAIL " + msg)


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def publication_failures(analysis, terminal_text):
    """Return named failures for rows about to be printed by a runner."""
    failures = []
    rows = analysis.get("processes") or {}
    if not isinstance(rows, dict) or not rows:
        failures.append({"branch": "arm_fields", "reason": "processes_missing"})
        rows = {}

    deltas = analysis.get("yardstick_noon_delta_ms") or {}
    yardstick_read = analysis.get("yardstick_read")
    yardstick_reason = None
    if yardstick_read == "MISSING" or not deltas:
        yardstick_reason = "yardstick_missing"
    elif not isinstance(deltas, dict) or any(
        not _numeric(value) for value in deltas.values()
    ):
        yardstick_reason = "yardstick_missing"
    elif any(abs(value) > YARDSTICK_LIMIT_MS for value in deltas.values()):
        yardstick_reason = "yardstick_delta_exceeds_1.5ms"
    elif yardstick_read != "COMPARABLE_TO_NOON":
        yardstick_reason = "yardstick_not_comparable"
    if yardstick_reason:
        failures.append({"branch": "yardstick", "reason": yardstick_reason})

    for pid, row in rows.items():
        if not isinstance(row, dict):
            failures.append(
                {"branch": "arm_fields", "pid": pid, "reason": "row_invalid"}
            )
            continue
        missing = [
            field for field in PUBLICATION_ROW_FIELDS if row.get(field) in (None, "")
        ]
        if not _numeric(row.get("prompt_tokens")) or row.get("prompt_tokens") <= 0:
            missing.append("prompt_tokens_invalid")
        if row.get("release_knob") != row.get("release"):
            missing.append("release_knob_mismatch")
        if not _numeric(row.get("median_ms")):
            missing.append("median_ms_invalid")
        reps = row.get("reps")
        if not isinstance(reps, list) or not reps:
            missing.append("repetitions_missing")
            reps = []
        for rep in reps:
            if (
                not isinstance(rep, dict)
                or not _numeric(rep.get("wall_ms"))
                or not rep.get("wall_unit")
            ):
                missing.append(
                    "rep_%s_wall_or_unit"
                    % (rep.get("rep") if isinstance(rep, dict) else "?")
                )
        if missing:
            failures.append(
                {
                    "branch": "arm_fields",
                    "pid": pid,
                    "reason": "missing_or_invalid_" + "+".join(missing),
                }
            )

    groups = {}
    for row in rows.values():
        if isinstance(row, dict) and _numeric(row.get("median_ms")):
            key = (row.get("face"), row.get("release"))
            groups.setdefault(key, []).append(row["median_ms"])
    for (face, release), values in groups.items():
        if len(values) < 2:
            continue
        spread = max(values) - min(values)
        if spread > SPREAD_LIMIT_MS:
            failures.append(
                {
                    "branch": "spread",
                    "face": face,
                    "release": release,
                    "reason": "spread_exceeds_2.11ms",
                    "spread_ms": spread,
                }
            )

    elapsed = analysis.get("active_card_elapsed_s")
    if not isinstance(elapsed, int) or isinstance(elapsed, bool) or elapsed < 0:
        failures.append(
            {"branch": "elapsed", "reason": "active_card_elapsed_s_missing"}
        )
    elif not re.search(r"active_card_elapsed_s=" + str(elapsed) + r"\b", terminal_text):
        failures.append({"branch": "elapsed", "reason": "elapsed_line_missing"})

    if PERCENTAGE_RE.search(terminal_text):
        failures.append({"branch": "percentage", "reason": "percentage_in_terminal"})
    return failures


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
            fail(
                "row %s names a bank path that does not exist: %s" % (tag, bank), fails
            )
        try:
            wall = float(fields["wall_ms"])
            tokens = int(fields["prompt_tokens"])
            printed = float(fields["pct_of_anchor"])
            yd = float(fields["yardstick_delta_ms"])
            spread = float(fields["spread_ms"])
        except Exception as exc:  # noqa: BLE001
            fail(
                "row %s has a non-numeric wall/tokens/pct/yardstick/spread: %s"
                % (tag, exc),
                fails,
            )
            continue
        key = fields.get("anchor_key", "").lower()
        rate = None
        for name, val in rates.items():
            if key and key in name:
                rate = val
                break
        if rate is None:
            fail(
                "row %s anchor_key %r matches no row in the frozen anchor table"
                % (tag, key),
                fails,
            )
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
        if abs(yd) > YARDSTICK_LIMIT_MS:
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
    print(
        "RESULT %d rows checked, 0 failures; every percentage recomputed from the frozen anchor table"
        % n_rows
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
