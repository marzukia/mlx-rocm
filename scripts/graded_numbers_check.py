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

import csv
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
    "build_record",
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
SHIPPED_PR_HEAD = "2614117e101a6b4689c145fd4ba2f52808802af5"


def expected_ship_label(head, state):
    if head == CANDIDATE_HEAD:
        return "NO"
    if head == PRIOR_PR_HEAD:
        return "NO_LONGER"
    if head in (CURRENT_PR_HEAD, SHIPPED_PR_HEAD):
        return "YES_SHIPPED_DEFAULT" if state == "REMOVED" else "YES_WHEEL_ONLY"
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


def read_build_record(path):
    """Return source-head/wheel pairs from a banked JSON, CSV, or env record."""
    pairs = set()
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)

        def walk(value):
            if isinstance(value, dict):
                head = value.get("source_head") or value.get("candidate_head")
                wheel = value.get("wheel_md5") or value.get("wheel_so_md5")
                if head and wheel:
                    pairs.add((str(head), str(wheel)))
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(document)
        return pairs
    if path.endswith(".csv"):
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                head = (
                    row.get("source_head")
                    or row.get("candidate_head")
                    or row.get("repo_head")
                )
                wheel = row.get("wheel_md5") or row.get("wheel_so_md5")
                if head and wheel:
                    pairs.add((head, wheel))
        return pairs
    values = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                values[key] = value
    head = values.get("source_head") or values.get("candidate_head")
    wheel = values.get("wheel_md5") or values.get("wheel_so_md5")
    if head and wheel:
        pairs.add((head, wheel))
    return pairs


def derive_expected_wheel(tag, fields, fails):
    record = fields.get("build_record", "")
    if not record:
        return None
    if not os.path.isfile(record):
        fail(f"row {tag} build record does not exist: {record}", fails)
        return None
    try:
        pairs = read_build_record(record)
    except Exception as exc:  # noqa: BLE001
        fail(f"row {tag} build record unreadable at {record}: {exc}", fails)
        return None
    build_head = fields.get("build_head") or fields.get("product_head", "")
    wheels = {wheel for head, wheel in pairs if head == build_head}
    if not wheels:
        fail(
            f"row {tag} build record {record} does not name build head {build_head}",
            fails,
        )
        return None
    if len(wheels) != 1:
        fail(
            f"row {tag} build record {record} has ambiguous wheels for build head {build_head}",
            fails,
        )
        return None
    expected = wheels.pop()
    if fields.get("wheel") != expected:
        fail(
            "row {} wheel {!r} does not match product head {} through build record {} (expected {})".format(
                tag, fields.get("wheel"), fields.get("product_head"), record, expected
            ),
            fails,
        )
    return expected


def main():
    fails = []
    if not os.path.exists(GRADED):
        print("FAIL graded-numbers file not found: " + GRADED)
        return 2
    try:
        with open(ANCHORS, encoding="utf-8") as handle:
            anchors = json.load(handle)["rows"]
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL anchor table unreadable at {ANCHORS}: {exc}")
        return 2
    rates = {}
    toks = {}
    for row in anchors:
        rates[row["model"].lower()] = float(row["prefill_tok_s"])
        toks[row["model"].lower()] = row.get("prompt_n", row.get("prompt_tokens"))
    unchecked = []

    with open(GRADED, encoding="utf-8") as handle:
        text = handle.read()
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
                fail(f"row {tag} is missing the {key} field", fails)
        product_head = fields.get("product_head", "")
        build_head = fields.get("build_head") or product_head
        if build_head != product_head:
            fail(
                f"row {tag} product head {product_head} does not match build head {build_head}",
                fails,
            )
        for label, head in (
            ("product head", product_head),
            ("build head", build_head),
        ):
            if head and not git_commit_exists(head):
                fail(f"row {tag} {label} does not exist: {head}", fails)
        derive_expected_wheel(tag, fields, fails)
        state_for_label = STATE_ALIASES.get(
            fields.get("state", "").upper(), fields.get("state", "").upper()
        )
        expected_label = expected_ship_label(product_head, state_for_label)
        actual_label = (
            fields.get("pr_ships", "").split()[0] if fields.get("pr_ships") else ""
        )
        if actual_label != expected_label:
            fail(
                f"row {tag} ship label does not match product head {product_head} (actual {actual_label!r}, expected {expected_label})",
                fails,
            )
        run_head = fields.get("run_head")
        harness_head = fields.get("harness_head")
        if bool(run_head) != bool(harness_head):
            fail(f"row {tag} must name both run head and harness head", fails)
        if run_head and harness_head and run_head != harness_head:
            fail(
                f"row {tag} harness head {harness_head} does not match run head {run_head}",
                fails,
            )
        for label, head in (("run head", run_head), ("harness head", harness_head)):
            if head and not git_commit_exists(head):
                fail(f"row {tag} {label} does not exist: {head}", fails)
        bank = fields.get("bank", "")
        if bank and not os.path.exists(bank):
            fail(f"row {tag} names a bank path that does not exist: {bank}", fails)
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
                f"row {tag} has a non-numeric wall/tokens/pct/yardstick/spread: {exc}",
                fails,
            )
            continue
        key = fields.get("anchor_key", "").lower()
        matches = [(n, v, toks[n]) for n, v in rates.items() if key and key in n]
        if len(matches) != 1:
            fail(
                f"row {tag} anchor_key {key!r} matches {len(matches)} rows in the frozen anchor table (must be exactly 1, otherwise the denominator is not pinned)",
                fails,
            )
            continue
        _name, rate, anchor_tokens = matches[0]
        our_tokens = int(fields.get("prompt_tokens", -1))
        delta = our_tokens - int(anchor_tokens)
        if abs(delta) > 2:
            fail(
                f"row {tag} prompt_tokens={our_tokens} but the anchor row it divides by was banked at prompt_n={anchor_tokens} (delta {delta}, more than 2) - the two sides of the rate are different jobs",
                fails,
            )
            continue
        if delta != 0 and not fields.get("token_delta"):
            fail(
                f"row {tag} divides by an anchor banked at prompt_n={anchor_tokens} but measured {our_tokens} tokens; the row must state token_delta={delta:+d} so the denominator move is disclosed",
                fails,
            )
            continue
        if (
            delta != 0
            and fields.get("token_delta")
            and fields.get("token_delta").lstrip("+-") != str(abs(delta))
        ):
            fail(
                f"row {tag} declares token_delta={fields.get('token_delta')} but the anchor/row difference is {abs(delta)}",
                fails,
            )
            continue
        ours = tokens / (wall / 1000.0)
        recomputed = 100.0 * ours / rate
        if abs(recomputed - printed) > TOL_PCT:
            fail(
                f"row {tag} prints {printed:.2f} per cent but the wall and anchor give {recomputed:.2f} per cent (off {abs(recomputed - printed):.2f} pt)",
                fails,
            )
        state_raw = fields.get("state", "")
        state = STATE_ALIASES.get(state_raw.upper())
        if state is None:
            fail(
                f"row {tag} state={state_raw!r} is not PRESENT or REMOVED, so the cross-session band is undefined for it",
                fails,
            )
            state = "PRESENT"
        band_state_raw = fields.get("band_state", state_raw).upper()
        band_state = STATE_ALIASES.get(band_state_raw)
        if band_state is None:
            fail(
                f"row {tag} band_state={band_state_raw!r} is not PRESENT or REMOVED",
                fails,
            )
            band_state = state
        if abs(yd) > 1.5:
            fail(
                f"row {tag} yardstick delta {yd:.3f} ms is outside the 1.5 ms session-validity band; its percentage may not be quoted as a gate verdict",
                fails,
            )
        band = CROSS_SESSION_SPREAD_MS[band_state]
        if abs(cross_band - band) > 0.0001:
            fail(
                f"row {tag} cross-session band {cross_band:.2f} ms does not match the {band:.2f} ms band for state {band_state}",
                fails,
            )
        want = "PASS" if printed >= 80.0 else "FAIL"
        word = fields.get("verdict_vs_80", "").upper()
        if word in ("PASS", "FAIL") and word != want:
            fail(
                "row {} prints verdict_vs_80={} but {:.2f} per cent against an 80 line is {}".format(
                    tag, fields.get("verdict_vs_80"), printed, want
                ),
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
                        with open(path, encoding="utf-8") as handle:
                            doc = json.load(handle)
                    except Exception as exc:  # noqa: BLE001
                        fail(
                            f"row {tag} raw json unreadable at {path}: {exc}",
                            fails,
                        )
                        continue
                    raw_wheel = (
                        doc.get("wheel_so_md5") if isinstance(doc, dict) else None
                    )
                    if raw_wheel and raw_wheel != fields.get("wheel"):
                        fail(
                            "row {} raw wheel {} does not match claimed wheel {} at {}".format(
                                tag, raw_wheel, fields.get("wheel"), path
                            ),
                            fails,
                        )
                    raw_repo_head = (
                        doc.get("repo_head") if isinstance(doc, dict) else None
                    )
                    if run_head and raw_repo_head and raw_repo_head != run_head:
                        fail(
                            f"row {tag} raw repo head {raw_repo_head} does not match run head {run_head} at {path}",
                            fails,
                        )
                    reps = doc.get("reps") if isinstance(doc, dict) else None
                    steady = (
                        [r["wall_ms"] for r in reps if not r.get("cold")]
                        if reps
                        else []
                    )
                    if not steady:
                        fail(
                            f"row {tag} raw json at {path} has no steady repetitions",
                            fails,
                        )
                        continue
                    seen.append(statistics.median(steady))
            if not seen:
                fail(f"row {tag} raw_glob {raw_glob!r} matched no files", fails)
            else:
                recomputed = statistics.median(seen)
                if abs(recomputed - wall) > 0.001:
                    fail(
                        f"row {tag} prints wall_ms={wall:.4f} but the raw jsons it names median to {recomputed:.4f} ms (off {abs(recomputed - wall):.4f}) over {len(seen)} processes",
                        fails,
                    )
        spread_provenance = fields.get("spread_band_provenance", "cross-session spread")
        if spread > spread_band:
            fail(
                f"row {tag} between-process spread {spread:.3f} ms exceeds the {spread_band:.2f} ms {spread_provenance} band for state {band_state}; the face is UNRESOLVED, not a verdict",
                fails,
            )
    if n_rows == 0:
        print("FAIL no ROW lines found in " + GRADED)
        return 1
    if unchecked:
        print(
            f"NOTE {len(unchecked)} row(s) have no raw_glob, so their walls are not reproducible from raw json by this check: {', '.join(unchecked)}"
        )
    if fails:
        print(f"RESULT {n_rows} rows checked, {len(fails)} failures")
        return 1
    print(
        f"RESULT {n_rows} rows checked, 0 failures; percentages recomputed from the frozen anchor table, {n_rows - len(unchecked)} rows reproduced from their raw jsons"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
