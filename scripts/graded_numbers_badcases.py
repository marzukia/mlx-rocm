#!/usr/bin/env python3
"""Planted bad cases for scripts/graded_numbers_check.py.

Every check that grades a number in evidence/p13-1218/GRADED-NUMBERS.md is
shown FAILING on a deliberate defect before its clean pass is quoted (the
standing rule: a check I have not seen fail proves nothing). Each case edits one
field of one row in a throwaway copy of the graded file, runs the real checker
on that copy, and requires both a non-zero exit and the expected reason fragment
in the output. An empty file is planted too, so a vacuous pass cannot hide.

Run from the repo root: python3 scripts/graded_numbers_badcases.py
"""

import os
import re
import subprocess
import sys
import tempfile

CHECKER = "scripts/graded_numbers_check.py"
GRADED = "evidence/p13-1218/GRADED-NUMBERS.md"
B279 = "evidence/p13-1218/r279-region-a-board/attempt1/"

# (name, row tag, {key: new value}, expected reason fragment)
# A value of None removes the field; a value starting with "@" appends it.
CASES = [
    ("wall_tampered", "07", {"wall_ms": "122.3805"}, "but the wall and anchor give"),
    (
        "raw_points_at_another_face",
        "01",
        {"raw_glob": B279 + "board_llama31-8b_*.json"},
        "the raw jsons it names median to",
    ),
    (
        "raw_glob_matches_nothing",
        "01",
        {"raw_glob": B279 + "board_nosuchface_*.json"},
        "matched no files",
    ),
    (
        "token_delta_removed",
        "02",
        {"token_delta": None},
        "must state token_delta=+1",
    ),
    (
        "token_delta_wrong",
        "02",
        {"token_delta": "+3"},
        "declares token_delta=+3",
    ),
    (
        "spread_over_band",
        "03",
        {"spread_ms": "9.999"},
        "exceeds the 7.11 ms cross-session spread band",
    ),
    (
        "yardstick_drift",
        "03",
        {"yardstick_delta_ms": "2.900"},
        "outside the 1.5 ms session-validity band",
    ),
    (
        "verdict_word_lies",
        "07",
        {"verdict_vs_80": "FAIL"},
        "against an 80 line is PASS",
    ),
    ("pr_ships_removed", "02", {"pr_ships": None}, "missing the pr_ships field"),
    ("wheel_removed", "02", {"wheel": None}, "missing the wheel field"),
    (
        "anchor_key_ambiguous",
        "02",
        {"anchor_key": "llama"},
        "matches 2 rows in the frozen anchor table",
    ),
    (
        "anchor_key_unknown",
        "02",
        {"anchor_key": "nosuchface"},
        "matches 0 rows in the frozen anchor table",
    ),
    (
        "bank_path_absent",
        "09",
        {"bank": "evidence/p13-1218/r251-nosuch-bank/"},
        "bank path that does not exist",
    ),
    ("state_unknown", "08", {"state": "SOMETIMES"}, "is not PRESENT or REMOVED"),
    (
        "product_head_removed",
        "02",
        {"product_head": None},
        "missing the product_head field",
    ),
    (
        "wheel_head_mismatch",
        "02",
        {"wheel": "d69f4b2b0309397d38f26a4fcab4aa26"},
        "does not match product head",
    ),
    (
        "ship_label_mismatch",
        "02",
        {"pr_ships": "YES_WHEEL_ONLY"},
        "ship label does not match product head",
    ),
    (
        "cross_session_band_wrong",
        "13",
        {"cross_session_band_ms": "2.11"},
        "cross-session band 2.11 ms does not match",
    ),
]


def edit_row(text, tag, changes):
    """Rewrite one | ROW tag | line by replacing, appending, or removing fields."""
    pat = r"^(\| ROW %s \|[^\n]*)$" % tag
    m = re.search(pat, text, re.M)
    if not m:
        raise AssertionError("row %s not found" % tag)
    line = m.group(1)
    for key, val in changes.items():
        if val is None:
            new = re.sub(r"\s*\|\s*%s=[^|]*" % re.escape(key), "", line)
            assert new != line, "field %s absent from row %s" % (key, tag)
            line = new
        elif val.startswith("@"):
            assert "%s=" % key not in line, "field %s already in row %s" % (key, tag)
            line = line.rstrip("|").rstrip() + " %s |" % val[1:]
        else:
            new = re.sub(
                r"%s=[^|]*" % re.escape(key),
                "%s=%s" % (key, val),
                line,
                count=1,
            )
            assert new != line, "field %s absent from row %s" % (key, tag)
            line = new
    return text[: m.start()] + line + text[m.end() :]


def run(path, cwd):
    res = subprocess.run(
        [sys.executable, CHECKER, path], capture_output=True, text=True, cwd=cwd
    )
    return res.returncode, res.stdout + res.stderr


def main():
    if not os.path.exists(GRADED):
        print("FAIL graded file not found: %s" % GRADED)
        return 2
    if not os.path.exists(CHECKER):
        print("FAIL checker not found: %s" % CHECKER)
        return 2
    root = os.getcwd()
    text = open(GRADED, encoding="utf-8").read()
    problems = 0
    with tempfile.TemporaryDirectory(prefix="gnc-badcases-") as tmp:
        for name, tag, changes, expect in CASES:
            try:
                edited = edit_row(text, tag, changes)
            except AssertionError as exc:
                print("FAIL case %s: %s" % (name, exc))
                problems += 1
                continue
            if edited == text:
                print("FAIL case %s: the edit changed nothing (vacuous case)" % name)
                problems += 1
                continue
            path = os.path.join(tmp, "GRADED-%s.md" % name)
            open(path, "w", encoding="utf-8").write(edited)
            rc, out = run(path, root)
            if rc == 0:
                print("FAIL case %s: the checker PASSED a planted defect" % name)
                problems += 1
                continue
            if expect not in out:
                print(
                    "FAIL case %s: rc=%d but the expected reason %r is absent; output: %s"
                    % (name, rc, expect, out.strip()[:300])
                )
                problems += 1
                continue
            print("FIRE %-28s row %s rc=%d reason matched" % (name, tag, rc))
        empty = os.path.join(tmp, "GRADED-empty.md")
        open(empty, "w", encoding="utf-8").write("")
        rc, _ = run(empty, root)
        if rc == 0:
            print("FAIL case empty_file: the checker passed an empty file")
            problems += 1
        else:
            print("FIRE %-28s rc=%d" % ("empty_file", rc))

    rc, out = run(GRADED, root)
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    print("CLEAN real file: rc=%d %s" % (rc, tail))
    if rc != 0:
        problems += 1
    total = len(CASES) + 1
    if problems:
        print(
            "RESULT %d/%d planted bad cases fire, %d problems"
            % (total - problems, total, problems)
        )
        return 1
    print(
        "RESULT %d/%d planted bad cases fire and the real file passes" % (total, total)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
