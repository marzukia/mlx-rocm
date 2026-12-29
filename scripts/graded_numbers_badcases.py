#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""Planted bad cases for scripts/graded_numbers_check.py.

Every check that grades a number in evidence/p13-1218/GRADED-NUMBERS.md is
shown FAILING on a deliberate defect before its clean pass is quoted (the
standing rule: a check I have not seen fail proves nothing). Each case edits one
field of one row in a throwaway copy of the graded file, runs the real checker
on that copy, and requires both a non-zero exit and the expected reason fragment
in the output. An empty file is planted too, so a vacuous pass cannot hide.

Run from the repo root: python3 scripts/graded_numbers_badcases.py
Focused wheel-to-source coverage: python3 scripts/graded_numbers_badcases.py --wheel-source-only
"""

import json
import os
import re
import subprocess
import sys
import tempfile

CHECKER = "scripts/graded_numbers_check.py"
GRADED = "evidence/p13-1218/GRADED-NUMBERS.md"
B279 = "evidence/p13-1218/r279-region-a-board/attempt1/"
CANDIDATE_HEAD = "17b7e4953e37187595d783d51704f4fb879998e1"
CURRENT_PR_HEAD = "ec9afe467ae670fef79f32ec77b04b861336b49a"
WHEEL_SOURCE_CASES = {
    "wheel_head_mismatch",
    "wheel_source_record_removed",
    "wheel_source_record_absent",
    "wheel_source_head_mismatch",
    "harness_head_mismatch",
    "wheel_source_record_tampered",
}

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
    (
        "wheel_source_record_removed",
        "02",
        {"build_record": None},
        "missing the build_record field",
    ),
    (
        "wheel_source_record_absent",
        "02",
        {"build_record": "evidence/p13-1218/r287-candidate-delta/nosuch-record.json"},
        "build record does not exist",
    ),
    (
        "wheel_source_head_mismatch",
        "13",
        {"build_head": CANDIDATE_HEAD},
        "does not name build head",
    ),
    (
        "harness_head_mismatch",
        "13",
        {"harness_head": CURRENT_PR_HEAD},
        "does not match run head",
    ),
]


def edit_row(text, tag, changes):
    """Rewrite one | ROW tag | line by replacing, appending, or removing fields."""
    pat = rf"^(\| ROW {tag} \|[^\n]*)$"
    m = re.search(pat, text, re.MULTILINE)
    if not m:
        raise AssertionError(f"row {tag} not found")
    line = m.group(1)
    for key, val in changes.items():
        if val is None:
            new = re.sub(rf"\s*\|\s*{re.escape(key)}=[^|]*", "", line)
            assert new != line, f"field {key} absent from row {tag}"
            line = new
        elif val.startswith("@"):
            assert f"{key}=" not in line, f"field {key} already in row {tag}"
            line = line.rstrip("|").rstrip() + f" {val[1:]} |"
        else:
            new = re.sub(
                rf"{re.escape(key)}=[^|]*",
                f"{key}={val}",
                line,
                count=1,
            )
            assert new != line, f"field {key} absent from row {tag}"
            line = new
    return text[: m.start()] + line + text[m.end() :]


def run(path, cwd):
    res = subprocess.run(
        [sys.executable, CHECKER, path],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    return res.returncode, res.stdout + res.stderr


def run_tampered_record_case(text, tmp, root):
    source = "evidence/p13-1218/r287-candidate-delta/object-report.json"
    with open(source, encoding="utf-8") as handle:
        document = json.load(handle)
    document["candidate_wheel_provenance"][
        "wheel_md5"
    ] = "d69f4b2b0309397d38f26a4fcab4aa26"
    record = os.path.join(tmp, "tampered-build-record.json")
    with open(record, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    edited = edit_row(text, "02", {"build_record": record})
    path = os.path.join(tmp, "GRADED-wheel-source-record-tampered.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(edited)
    rc, out = run(path, root)
    expect = "does not match product head"
    if rc == 0 or expect not in out:
        print(
            f"FAIL case wheel_source_record_tampered: rc={rc} expected {expect!r}; output: {out.strip()[:300]}"
        )
        return False
    print(f"FIRE {'wheel_source_record_tampered':<28} row 02 rc={rc} reason matched")
    return True


def main():
    args = sys.argv[1:]
    if args not in ([], ["--wheel-source-only"]):
        print(
            "usage: graded_numbers_badcases.py [--wheel-source-only]", file=sys.stderr
        )
        return 2
    focused = bool(args)
    cases = [case for case in CASES if not focused or case[0] in WHEEL_SOURCE_CASES]
    if not os.path.exists(GRADED):
        print(f"FAIL graded file not found: {GRADED}")
        return 2
    if not os.path.exists(CHECKER):
        print(f"FAIL checker not found: {CHECKER}")
        return 2
    root = os.getcwd()
    with open(GRADED, encoding="utf-8") as handle:
        text = handle.read()
    problems = 0
    with tempfile.TemporaryDirectory(prefix="gnc-badcases-") as tmp:
        for name, tag, changes, expect in cases:
            try:
                edited = edit_row(text, tag, changes)
            except AssertionError as exc:
                print(f"FAIL case {name}: {exc}")
                problems += 1
                continue
            if edited == text:
                print(f"FAIL case {name}: the edit changed nothing (vacuous case)")
                problems += 1
                continue
            path = os.path.join(tmp, f"GRADED-{name}.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(edited)
            rc, out = run(path, root)
            if rc == 0:
                print(f"FAIL case {name}: the checker PASSED a planted defect")
                problems += 1
                continue
            if expect not in out:
                print(
                    f"FAIL case {name}: rc={rc} but the expected reason {expect!r} is absent; output: {out.strip()[:300]}"
                )
                problems += 1
                continue
            print(f"FIRE {name:<28} row {tag} rc={rc} reason matched")
        empty = os.path.join(tmp, "GRADED-empty.md")
        with open(empty, "w", encoding="utf-8"):
            pass
        rc, _ = run(empty, root)
        if rc == 0:
            print("FAIL case empty_file: the checker passed an empty file")
            problems += 1
        else:
            print(f"FIRE {'empty_file':<28} rc={rc}")
        if not run_tampered_record_case(text, tmp, root):
            problems += 1

    rc, out = run(GRADED, root)
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    print(f"CLEAN real file: rc={rc} {tail}")
    if rc != 0:
        problems += 1
    total = len(cases) + 2
    if problems:
        print(
            f"RESULT {total - problems}/{total} planted bad cases fire, {problems} problems"
        )
        return 1
    print(f"RESULT {total}/{total} planted bad cases fire and the real file passes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
