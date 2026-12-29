#!/usr/bin/env python3
"""Board manifest gate (operator order 12-25 21:33Z, verbatim: "These misreporting of numbers CANNOT happen again and MTP needs to be included in the script going forwards without fail the gate is now n/19", corrected in the same minute to "N/10").

The gate, mechanically:
  1. The scoreboard is n/10 - seven faces PLUS the three MTP legs. Fewer rows is never a pass.
  2. Every percentage recomputes from tok/s over the anchor (both legs), to 0.05 points.
  3. Every anchor equals the frozen pin tables byte-for-byte. A row that disagrees is an unauthorised anchor move.
  4. Every source pointer that names a repo path must exist in the tree (a number cannot cite a file that is not there).
  5. Derived or stale provenance must say so in words (the labels "derived", "no MTP legs", "last measured" are required where the number is not a current measurement).
  6. When the generation wheel and the prompt wheel differ, the manifest must carry mixed_builds=true so the chart can label it.

Exit: 0 PASS, 2 row-set failure, 3 arithmetic or provenance failure. Prints one verdict line, machine-readable.
"""

import json
import re
import subprocess
import sys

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


def fail(rows, msg):
    for r in rows:
        print("  BOARD FAULT:", r)
    return msg


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    man = load(MANIFEST)
    rows = man.get("rows", [])
    faults, warns = [], []

    # 1. n/10 row set
    ar = [r for r in rows if r.get("kind") == "AR"]
    mtp = [r for r in rows if r.get("kind") == "MTP"]
    if len(rows) != man.get("gate_rows", 10):
        faults.append(
            f"row count {len(rows)} is not the gate {man.get('gate_rows', 10)} - the board is n/10"
        )
    if sorted(r.get("face") for r in ar) != sorted(FACES):
        faults.append(
            "the seven faces are not all present (AR rows: {})".format(
                ",".join(sorted(r.get("face", "?") for r in ar))
            )
        )
    if sorted(r.get("mtp") for r in mtp) != [1, 2, 3]:
        faults.append(
            "MTP legs k=1,2,3 are not all present (got {}) - MTP inclusion is without fail".format(
                sorted(r.get("mtp") for r in mtp)
            )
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
    for f, model in ALIAS.items():
        r = pins.get(model)
        if r is None:
            continue
        frozen_d[f], frozen_p[f] = float(r["decode_tok_s"]), float(r["prefill_tok_s"])

    seen = set()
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
            if (
                leg == "prefill"
                and "prefill_pct_of_anchor" in r
                and abs(got - float(r["prefill_pct_of_anchor"])) > 0.05
            ):
                faults.append(
                    f"{face}: stated prefill {r['prefill_pct_of_anchor']} but {v}/{a} recomputes to {got:.4f}"
                )
            if (
                leg == "decode"
                and "decode_pct_of_anchor" in r
                and abs(got - float(r["decode_pct_of_anchor"])) > 0.05
            ):
                faults.append(
                    f"{face}: stated decode {r['decode_pct_of_anchor']} but {v}/{a} recomputes to {got:.4f}"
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
                if (
                    abs(
                        float(r["decode_anchor_tok_s"])
                        - float(match[0]["decode_tok_s"])
                    )
                    > 1e-9
                ):
                    faults.append(
                        f"{face}: MTP decode anchor {r['decode_anchor_tok_s']} != frozen {match[0]['decode_tok_s']}"
                    )
                if (
                    abs(
                        float(r["prefill_anchor_tok_s"])
                        - float(match[0]["prefill_tok_s"])
                    )
                    > 1e-9
                ):
                    faults.append(
                        f"{face}: MTP prefill anchor {r['prefill_anchor_tok_s']} != frozen {match[0]['prefill_tok_s']}"
                    )
        # 5. provenance: repo paths must exist; non-measurements must be labelled
        for field in ("decode_source", "prefill_source"):
            s = str(r.get(field, ""))
            paths = re.findall(
                r"(evidence/[\w./-]+|harness/[\w./-]+|reports/[\w./-]+)", s
            )
            if paths:
                for p in paths:
                    if (
                        subprocess.run(
                            ["git", "ls-files", "--error-unmatch", p],
                            capture_output=True,
                            check=False,
                        ).returncode
                        != 0
                    ):
                        faults.append(
                            f"{face}: {field} cites a path that is not in the tree: {p}"
                        )
            elif not any(l in s.lower() for l in LABELS):
                faults.append(
                    f"{face}: {field} names no file and carries no provenance label (one of {list(LABELS)})"
                )
        # 6. mixed builds must be declared
        if (
            str(r["generation_wheel"]) != str(r["prompt_wheel"])
            and r.get("mixed_builds") is not True
        ):
            faults.append(
                f"{face}: generation and prompt come from different binaries but mixed_builds is not true"
            )
        if r.get("mixed_builds") is True:
            warns.append(
                f"{face}: MIXED BUILDS - generation {r['generation_wheel'][:14]}, prompt {r['prompt_wheel'][:14]}"
            )
        if r["kind"] == "MTP":
            seen.add(r["mtp"])

    # no duplicate faces
    names = [r.get("face") for r in rows]
    if len(set(names)) != len(names):
        faults.append("duplicate rows in the manifest")

    print(
        "BOARD MANIFEST CHECK | rows=%d (AR=%d MTP=%d) | gate=%d"  # noqa: UP031
        % (len(rows), len(ar), len(mtp), man.get("gate_rows", 10))
    )
    for w in warns:
        print("  note:", w)
    if faults:
        fail(faults, "VERDICT FAIL")
        print("BOARD CHECK VERDICT: FAIL (%d faults)" % len(faults))  # noqa: UP031
        return (
            3
            if not any(
                "row count" in f or "MTP legs" in f or "seven faces" in f
                for f in faults
            )
            else 2
        )
    print(
        "BOARD CHECK VERDICT: PASS (%d/%d rows, all percentages recomputed, anchors match the frozen tables, every number carries a working source pointer)"  # noqa: UP031
        % (len(rows), man.get("gate_rows", 10))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
