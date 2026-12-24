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

import glob
import json
import os
import statistics
import subprocess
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
    "product_head",
    "band_state",
    "cross_session_band_ms",
    "bank",
]

TOL_PCT = 0.01  # printed percentage must match the recomputation to 0.01 pt

# These are cross-session spread bands, not the retired within-session
# between-process rulers. Each row declares band_state and cross_session_band_ms;
# the checker validates both against this record-derived table.
CROSS_SESSION_SPREAD_MS = {"PRESENT": 7.11, "REMOVED": 0.52}
STATE_ALIASES = {
    "PRESENT": "PRESENT",
    "REMOVED": "REMOVED",
    "ON": "PRESENT",
    "OFF": "REMOVED",
}

CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
PRIOR_PR_HEAD = "ff7bb2589018cc079e375d65d5d44e89dc19fffc"
CURRENT_PR_HEAD = "ec9afe467ae670fef79f32ec77b04b861336b49a"
EXECUTED_OFF_HEAD = "39610a542d181971ae30643ca64691f7c7777d31"
WHEEL_BY_HEAD = {
    CANDIDATE_HEAD: "2c9dfd4e5611b5defd39e3d745d4c95d",
    PRIOR_PR_HEAD: "637ff91e27b1ed966bec41335bd6e674",
    CURRENT_PR_HEAD: "d69f4b2b0309397d38f26a4fcab4aa26",
    EXECUTED_OFF_HEAD: "d69f4b2b0309397d38f26a4fcab4aa26",
}


def expected_ship_label(head, state):
    if head == CANDIDATE_HEAD:
        return "NO"
    if head == PRIOR_PR_HEAD:
        return "NO_LONGER"
    if head == CURRENT_PR_HEAD:
        return "YES_SHIPPED_DEFAULT" if state == "REMOVED" else "YES_WHEEL_ONLY"
    if head == EXECUTED_OFF_HEAD:
        return "YES_SHIPPED_DEFAULT"
    return None


def git_commit_exists(head):
    return (
        subprocess.run(
            ["git", "cat-file", "-e", head + "^{commit}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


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
    toks = {}
    for row in anchors:
        rates[row["model"].lower()] = float(row["prefill_tok_s"])
        toks[row["model"].lower()] = row.get("prompt_n", row.get("prompt_tokens"))
    unchecked = []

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
        product_head = fields.get("product_head", "")
        expected_wheel = WHEEL_BY_HEAD.get(product_head)
        if expected_wheel is None:
            fail(
                "row %s product head %r is not in the validated head/wheel map"
                % (tag, product_head),
                fails,
            )
        else:
            if not git_commit_exists(product_head):
                fail(
                    "row %s product head does not exist: %s" % (tag, product_head),
                    fails,
                )
            if fields.get("wheel") != expected_wheel:
                fail(
                    "row %s wheel %r does not match product head %s (expected %s)"
                    % (tag, fields.get("wheel"), product_head, expected_wheel),
                    fails,
                )
            state_for_label = STATE_ALIASES.get(
                fields.get("state", "").upper(), fields.get("state", "").upper()
            )
            expected_label = expected_ship_label(product_head, state_for_label)
            actual_label = (
                fields.get("pr_ships", "").split()[0] if fields.get("pr_ships") else ""
            )
            if actual_label != expected_label:
                fail(
                    "row %s ship label does not match product head %s (actual %r, expected %s)"
                    % (tag, product_head, actual_label, expected_label),
                    fails,
                )
        build_head = fields.get("build_head")
        run_head = fields.get("run_head")
        if build_head:
            expected_build_wheel = WHEEL_BY_HEAD.get(build_head)
            if (
                expected_build_wheel is None
                or fields.get("wheel") != expected_build_wheel
            ):
                fail(
                    "row %s build head %r does not match the claimed wheel"
                    % (tag, build_head),
                    fails,
                )
            if not git_commit_exists(build_head):
                fail("row %s build head does not exist: %s" % (tag, build_head), fails)
        if run_head and not git_commit_exists(run_head):
            fail("row %s run head does not exist: %s" % (tag, run_head), fails)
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
            cross_band = float(fields["cross_session_band_ms"])
            spread_band = cross_band
            if fields.get("spread_band_ms"):
                spread_band = float(fields["spread_band_ms"])
        except Exception as exc:  # noqa: BLE001
            fail(
                "row %s has a non-numeric wall/tokens/pct/yardstick/spread: %s"
                % (tag, exc),
                fails,
            )
            continue
        key = fields.get("anchor_key", "").lower()
        matches = [(n, v, toks[n]) for n, v in rates.items() if key and key in n]
        if len(matches) != 1:
            fail(
                "row %s anchor_key %r matches %d rows in the frozen anchor table (must be exactly 1, otherwise the denominator is not pinned)"
                % (tag, key, len(matches)),
                fails,
            )
            continue
        _name, rate, anchor_tokens = matches[0]
        our_tokens = int(fields.get("prompt_tokens", -1))
        delta = our_tokens - int(anchor_tokens)
        if abs(delta) > 2:
            fail(
                "row %s prompt_tokens=%s but the anchor row it divides by was banked at prompt_n=%s (delta %d, more than 2) - the two sides of the rate are different jobs"
                % (tag, our_tokens, anchor_tokens, delta),
                fails,
            )
            continue
        if delta != 0 and not fields.get("token_delta"):
            fail(
                "row %s divides by an anchor banked at prompt_n=%s but measured %d tokens; the row must state token_delta=%+d so the denominator move is disclosed"
                % (tag, anchor_tokens, our_tokens, delta),
                fails,
            )
            continue
        if (
            delta != 0
            and fields.get("token_delta")
            and fields.get("token_delta").lstrip("+-") != str(abs(delta))
        ):
            fail(
                "row %s declares token_delta=%s but the anchor/row difference is %d"
                % (tag, fields.get("token_delta"), abs(delta)),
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
        state = STATE_ALIASES.get(state_raw.upper())
        if state is None:
            fail(
                "row %s state=%r is not PRESENT or REMOVED, so the cross-session band is undefined for it"
                % (tag, state_raw),
                fails,
            )
            state = "PRESENT"
        band_state_raw = fields.get("band_state", state_raw).upper()
        band_state = STATE_ALIASES.get(band_state_raw)
        if band_state is None:
            fail(
                "row %s band_state=%r is not PRESENT or REMOVED"
                % (tag, band_state_raw),
                fails,
            )
            band_state = state
        if abs(yd) > 1.5:
            fail(
                "row %s yardstick delta %.3f ms is outside the 1.5 ms session-validity band; its percentage may not be quoted as a gate verdict"
                % (tag, yd),
                fails,
            )
        band = CROSS_SESSION_SPREAD_MS[band_state]
        if abs(cross_band - band) > 0.0001:
            fail(
                "row %s cross-session band %.2f ms does not match the %.2f ms band for state %s"
                % (tag, cross_band, band, band_state),
                fails,
            )
        want = "PASS" if printed >= 80.0 else "FAIL"
        word = fields.get("verdict_vs_80", "").upper()
        if word in ("PASS", "FAIL") and word != want:
            fail(
                "row %s prints verdict_vs_80=%s but %.2f per cent against an 80 line is %s"
                % (tag, fields.get("verdict_vs_80"), printed, want),
                fails,
            )
        raw_glob = fields.get("raw_glob", "").strip()
        if not raw_glob:
            unchecked.append(tag)
        else:
            seen = []
            for pat in [g.strip() for g in raw_glob.split(",") if g.strip()]:
                for path in sorted(glob.glob(pat)):
                    try:
                        doc = json.load(open(path, encoding="utf-8"))
                    except Exception as exc:  # noqa: BLE001
                        fail(
                            "row %s raw json unreadable at %s: %s" % (tag, path, exc),
                            fails,
                        )
                        continue
                    reps = doc.get("reps") if isinstance(doc, dict) else None
                    steady = (
                        [r["wall_ms"] for r in reps if not r.get("cold")]
                        if reps
                        else []
                    )
                    if not steady:
                        fail(
                            "row %s raw json at %s has no steady repetitions"
                            % (tag, path),
                            fails,
                        )
                        continue
                    seen.append(statistics.median(steady))
            if not seen:
                fail("row %s raw_glob %r matched no files" % (tag, raw_glob), fails)
            else:
                recomputed = statistics.median(seen)
                if abs(recomputed - wall) > 0.001:
                    fail(
                        "row %s prints wall_ms=%.4f but the raw jsons it names median to %.4f ms (off %.4f) over %d processes"
                        % (tag, wall, recomputed, abs(recomputed - wall), len(seen)),
                        fails,
                    )
        spread_provenance = fields.get("spread_band_provenance", "cross-session spread")
        if spread > spread_band:
            fail(
                "row %s between-process spread %.3f ms exceeds the %.2f ms %s band for state %s; the face is UNRESOLVED, not a verdict"
                % (tag, spread, spread_band, spread_provenance, band_state),
                fails,
            )
    if n_rows == 0:
        print("FAIL no ROW lines found in " + GRADED)
        return 1
    if unchecked:
        print(
            "NOTE %d row(s) have no raw_glob, so their walls are not reproducible from raw json by this check: %s"
            % (len(unchecked), ", ".join(unchecked))
        )
    if fails:
        print("RESULT %d rows checked, %d failures" % (n_rows, len(fails)))
        return 1
    print(
        "RESULT %d rows checked, 0 failures; percentages recomputed from the frozen anchor table, %d rows reproduced from their raw jsons"
        % (n_rows, n_rows - len(unchecked))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
