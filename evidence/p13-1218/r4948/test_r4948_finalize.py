#!/usr/bin/env python3
"""Regression test for run 4948 window-A arm comparison."""

import json
import runpy
import sys
import tempfile
from pathlib import Path

FACES = [
    "llama32-3b",
    "phi4-mini",
    "mistral-7b",
    "llama31-8b",
    "gemma-4-e4b",
    "nemotron-e4b",
    "qwen35-4b",
]
SCRIPT = Path(__file__).with_name("r4948_finalize.py")


def run_case(base_logits, cand_logits):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out = root / "out"
        out.mkdir()
        banked = {"faces": {}}
        for face in FACES:
            banked["faces"][face] = {
                "stream_8": "banked-stream",
                "tokens_8": [1, 2],
                "logits_sha256": "banked-logits",
                "prompt_sha256": "banked-prompt",
                "prompt_tokens": 2,
                "banked_wall_ms": 100.0,
            }
            for arm, logits in (("base", base_logits), ("cand", cand_logits)):
                for round_number in range(1, 6):
                    path = (
                        out
                        / f"{arm}-r{round_number}-wa"
                        / face
                        / f"{face}-unprofiled.json"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    document = {
                        "reps": [{"wall_ms": 100.0, "cold": False}],
                        "output_gate": {
                            "stream_sha": "shared-stream",
                            "generated_token_ids": [1, 2],
                            "logits_sha256": logits,
                        },
                        "prompt_sha256": "shared-prompt",
                        "stream_stable": True,
                    }
                    path.write_text(json.dumps(document))
        banked_path = root / "banked.json"
        banked_path.write_text(json.dumps(banked))
        old_argv = sys.argv
        try:
            sys.argv = [str(SCRIPT), str(out), str(banked_path)]
            runpy.run_path(str(SCRIPT))
        finally:
            sys.argv = old_argv
        return json.loads((out / "analysis.json").read_text())


def main():
    shared = run_case("shared-logits", "shared-logits")
    differing = run_case("base-logits", "cand-logits")
    face = FACES[0]
    assert shared["gates"]["wa_exactness"][face]["base_vs_cand_same"] is True
    assert differing["gates"]["wa_exactness"][face]["base_vs_cand_same"] is False
    assert differing["gates"]["wa_banked"][face]["base"]["logits_sha256"] is False
    assert differing["gates"]["wa_banked"][face]["cand"]["logits_sha256"] is False
    print("PASS: identical observed arms pass; differing observed arms fail")


if __name__ == "__main__":
    main()
