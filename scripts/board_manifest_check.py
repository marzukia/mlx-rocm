#!/usr/bin/env python3
"""Board manifest gate (operator order 12-25 21:33Z, verbatim: "These misreporting of numbers CANNOT happen again and MTP needs to be included in the script going forwards without fail the gate is now n/19", corrected in the same minute to "N/10").

The gate, mechanically:
  1. The scoreboard is n/10 - seven faces PLUS the three MTP legs. Fewer rows is never a pass.
  2. Every percentage recomputes from tok/s over the anchor (both legs), to 0.05 points.
  3. Every anchor equals the frozen pin tables byte-for-byte. A row that disagrees is an unauthorised anchor move.
  4. Every source pointer that names a repo path must exist in the tree (a number cannot cite a file that is not there).
  5. Derived or stale provenance must say so in words (the labels "derived", "no MTP legs", "last measured" are required where the number is not a current measurement).
  6. When the generation wheel and the prompt wheel differ, the manifest must carry mixed_builds=true so the chart can label it.
  7. Wheel currency (added by the 12-26 cleanup): a row whose wheel differs from the board's current wheel is a fault. It is a note only when the row names that wheel AND the manifest declares a current wheel of its own. With no declaration the comparison is derived from the rows, so an off-board wheel gets no excuse and the board must state its wheel.
  8. Bank integrity (added by the 12-26 cleanup): every path a bank's MD5SUMS digests must be in git ls-files. A digest of a file an ignore rule swallowed is not evidence.

Run it from the tree root: the manifest, the pins and the banks resolve against the working directory, and gates 4 and 8 read that tree's git index.

Exit: 0 PASS, 2 row-set failure, 3 arithmetic, provenance or bank failure. Prints one verdict line, machine-readable.
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter

MANIFEST = sys.argv[1] if len(sys.argv) > 1 else "evidence/p13-1218/BOARD-MANIFEST.json"
DECODE_PINS = "harness/pins/llama-anchors-9070xt-1209.json"
MTP_PINS = "harness/pins/llama-mtp-anchors-9070xt-1214.json"
FACES = [
    "gemma-4-e4b",
    "llama31-8b",
    "nemotron-e4b",
    "qwen35-4b",
    "llama32-3b",
    "mistral-7b",
    "phi4-mini",
]
REQUIRED = [
    "face",
    "kind",
    "decode_tok_s",
    "decode_anchor_tok_s",
    "prefill_tok_s",
    "prefill_anchor_tok_s",
    "prefill_pct_of_anchor",
    "decode_source",
    "prefill_source",
    "generation_wheel",
    "prompt_wheel",
    "mixed_builds",
]
LABELS = ("derived", "no mtp legs", "last measured", "not re-run", "labelled")
# Each leg's own wheel field, and the manifest keys that declare the current one.
LEGS = {
    "generation_wheel": ("current_generation_wheel", "generation_wheel", "binary"),
    "prompt_wheel": ("current_prompt_wheel", "prompt_wheel"),
}
BOTH_LEGS = ("current_wheel", "board_wheel")
DIGEST_ROW = re.compile(r"^([0-9a-fA-F]{32,64})\s+\*?(.+?)\s*$")
SOURCE_PATH = re.compile(r"(evidence/[\w./-]+|harness/[\w./-]+|reports/[\w./-]+)")


def fail(rows, msg):
    for r in rows:
        print("  BOARD FAULT:", r)
    return msg


def load(p):
    with open(p) as f:
        return json.load(f)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def short(value):
    return str(value)[:16]


def current_wheel(man, rows, leg):
    """The board's current wheel for one leg: the declared one, else the wheel
    most rows agree on (derived). declared is False when the board states no
    current wheel, and then an off-board row cannot be excused."""
    for key in LEGS[leg] + BOTH_LEGS:
        if man.get(key):
            return str(man[key]), True
    seen = [str(r[leg]) for r in rows if r.get(leg)]
    if not seen:
        return None, False
    counts = Counter(seen)
    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0], False


def check_wheels(man, rows, faults, warns):
    """Gate 7: a number measured on another binary is only a note when the row
    says which binary and the board says which one is current."""
    current = {leg: current_wheel(man, rows, leg) for leg in LEGS}
    for r in rows:
        face = r.get("face", "?")
        named = str(r.get("wheel", ""))
        for leg in LEGS:
            cur, declared = current[leg]
            wheel = str(r.get(leg, ""))
            if cur is None or wheel == cur:
                continue
            names_it = bool(wheel) and wheel in named
            if declared and names_it:
                warns.append(
                    f"{face}: {leg} wheel {short(wheel)} is not the board's current "
                    f"wheel {short(cur)} - the row names it and the manifest declares "
                    "the current wheel, so it reads as a labelled older measurement"
                )
            else:
                why = (
                    "the row names it, but the manifest declares no current wheel, so "
                    "the comparison is derived from the rows"
                    if names_it
                    else "the row does not name that wheel"
                )
                faults.append(
                    f"{face}: {leg} wheel {short(wheel)} is not the board's current "
                    f"wheel {short(cur)} ({why}) - a number measured on an older "
                    "binary must name its wheel and the board must name the current one"
                )
    return current


def check_banks(faults):
    """Gate 8: every path a bank's MD5SUMS digests must be a tracked file."""
    tracked = set(git("ls-files").stdout.splitlines())
    banks = sorted(p for p in tracked if p.rsplit("/", 1)[-1] == "MD5SUMS")
    entries = unparsed = 0
    for bank in banks:
        head = bank.rsplit("/", 1)[0] if "/" in bank else ""
        with open(bank) as f:
            for line in f.read().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                row = DIGEST_ROW.match(line)
                if not row:
                    unparsed += 1
                    continue
                entries += 1
                path = (
                    os.path.normpath(f"{head}/{row.group(2)}") if head else row.group(2)
                )
                if path not in tracked:
                    faults.append(
                        f"bank {bank}: {path} is digested but is not in git ls-files "
                        "(an ignore rule swallowed it - git add -f it or drop the digest)"
                    )
    return banks, entries, unparsed


def main():
    man = load(MANIFEST)
    rows = man.get("rows", [])
    faults, warns = [], []

    # 1. n/10 row set
    ar = [r for r in rows if r.get("kind") == "AR"]
    mtp = [r for r in rows if r.get("kind") == "MTP"]
    gate = man.get("gate_rows", 10)
    if len(rows) != gate:
        faults.append(
            f"row count {len(rows)} is not the gate {gate} - the board is n/10"
        )
    if sorted(r.get("face") for r in ar) != sorted(FACES):
        faults.append(
            "the seven faces are not all present (AR rows: "
            + ",".join(sorted(r.get("face", "?") for r in ar))
            + ")"
        )
    if sorted(r.get("mtp") for r in mtp) != [1, 2, 3]:
        faults.append(
            "MTP legs k=1,2,3 are not all present (got "
            + str(sorted(r.get("mtp") for r in mtp))
            + ") - MTP inclusion is without fail"
        )

    # frozen anchors
    pins = {str(r.get("model")): r for r in load(DECODE_PINS).get("rows", [])}
    mtp_pins = load(MTP_PINS).get("rows", [])
    # pin-table model names are not the lane's face keys; alias explicitly, and a miss is a fault below
    ALIAS = {
        "gemma-4-e4b": "Gemma 4 E4B it",
        "llama31-8b": "Llama-3.1-8B-Instruct",
        "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B",
        "qwen35-4b": "Qwen3.5-4B",
        "llama32-3b": "Llama-3.2-3B-Instruct",
        "mistral-7b": "Mistral-7B-Instruct-v0.3",
        "phi4-mini": "Phi-4-mini",
    }
    frozen_d, frozen_p = {}, {}
    for face, model in ALIAS.items():
        r = pins.get(model)
        if r is None:
            continue
        frozen_d[face] = float(r["decode_tok_s"])
        frozen_p[face] = float(r["prefill_tok_s"])

    for r in rows:
        face = r.get("face", "?")
        # 2. required fields
        miss = [k for k in REQUIRED if k not in r]
        if miss:
            faults.append(f"{face}: missing fields {miss}")
            continue
        # 3. recompute percentages
        for leg, v, a in (
            ("decode", r["decode_tok_s"], r["decode_anchor_tok_s"]),
            ("prefill", r["prefill_tok_s"], r["prefill_anchor_tok_s"]),
        ):
            if a in (0, None):
                faults.append(f"{face}: {leg} anchor missing")
                continue
            got = v / a * 100
            stated = f"{leg}_pct_of_anchor"
            if stated in r and abs(got - float(r[stated])) > 0.05:
                faults.append(
                    f"{face}: stated {leg} {r[stated]} but {v}/{a} recomputes to {got:.4f}"
                )
        # 4. anchor identity against the frozen tables
        if r["kind"] == "AR":
            if face not in frozen_d:
                faults.append(
                    f"{face}: not found in the frozen pin table - check the face name"
                )
            else:
                if abs(float(r["decode_anchor_tok_s"]) - frozen_d[face]) > 1e-9:
                    faults.append(
                        f"{face}: decode anchor {r['decode_anchor_tok_s']} != frozen {frozen_d[face]}"
                    )
                if abs(float(r["prefill_anchor_tok_s"]) - frozen_p[face]) > 1e-9:
                    faults.append(
                        f"{face}: prefill anchor {r['prefill_anchor_tok_s']} != frozen {frozen_p[face]}"
                    )
        else:
            k = r.get("mtp")
            match = [p for p in mtp_pins if str(p.get("draft_n_max")) == str(k)]
            if not match:
                faults.append(f"{face}: no k={k} row in the frozen MTP anchor table")
            else:
                for leg, key in (
                    ("decode", "decode_tok_s"),
                    ("prefill", "prefill_tok_s"),
                ):
                    if (
                        abs(float(r[f"{leg}_anchor_tok_s"]) - float(match[0][key]))
                        > 1e-9
                    ):
                        faults.append(
                            f"{face}: MTP {leg} anchor {r[f'{leg}_anchor_tok_s']} "
                            f"!= frozen {match[0][key]}"
                        )
        # 5. provenance: repo paths must exist; non-measurements must be labelled
        for field in ("decode_source", "prefill_source"):
            s = str(r.get(field, ""))
            paths = SOURCE_PATH.findall(s)
            if paths:
                for p in paths:
                    if git("ls-files", "--error-unmatch", p).returncode != 0:
                        faults.append(
                            f"{face}: {field} cites a path that is not in the tree: {p}"
                        )
            elif not any(lab in s.lower() for lab in LABELS):
                faults.append(
                    f"{face}: {field} names no file and carries no provenance label "
                    f"(one of {list(LABELS)})"
                )
        # 6. mixed builds must be declared
        gen, prompt = str(r["generation_wheel"]), str(r["prompt_wheel"])
        if gen != prompt and r.get("mixed_builds") is not True:
            faults.append(
                f"{face}: generation and prompt come from different binaries "
                "but mixed_builds is not true"
            )
        if r.get("mixed_builds") is True:
            warns.append(
                f"{face}: MIXED BUILDS - generation {gen[:14]}, prompt {prompt[:14]}"
            )

    # no duplicate faces
    names = [r.get("face") for r in rows]
    if len(set(names)) != len(names):
        faults.append("duplicate rows in the manifest")

    # 7. wheel currency, 8. bank integrity
    current = check_wheels(man, rows, faults, warns)
    banks, bank_entries, unparsed = check_banks(faults)
    bank_faults = [f for f in faults if "is digested but is not in git ls-files" in f]
    board_faults = [f for f in faults if f not in set(bank_faults)]

    print(
        f"BOARD MANIFEST CHECK | rows={len(rows)} (AR={len(ar)} MTP={len(mtp)}) | gate={gate}"
    )
    for leg, (cur, declared) in current.items():
        shown = short(cur) if cur else "none"
        how = (
            "declared"
            if declared
            else "derived from the rows (the manifest declares no current wheel)"
        )
        print(f"  {leg}: current wheel {shown} ({how})")
    print(
        f"BANK INTEGRITY | banks={len(banks)} entries={bank_entries} "
        f"digested-but-untracked={len(bank_faults)} unparsed-rows={unparsed}"
    )
    for w in warns:
        print("  note:", w)
    for b in bank_faults:
        print("  BANK FAULT:", b)
    if faults:
        fail(board_faults, "VERDICT FAIL")
        print(f"BOARD CHECK VERDICT: FAIL ({len(faults)} faults)")
        row_set = any(
            "row count" in f or "MTP legs" in f or "seven faces" in f for f in faults
        )
        return 2 if row_set else 3
    print(
        f"BOARD CHECK VERDICT: PASS ({len(rows)}/{gate} rows, all percentages recomputed, "
        "anchors match the frozen tables, every number carries a working source pointer, "
        "every bank digest is a tracked file)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
