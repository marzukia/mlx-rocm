#!/usr/bin/env python3
"""ARM D (cloudy W4 ruling 12-18): fa1459c on nemotron-e4b - the s09
scenario (the gate3 path, max_tokens=1024, the graded verdict). The
stream is diffed (the no-GPU record step) against the d0af30e battery
s09 output (the banked gate3 row) - the discriminator:
old-build-already-broke vs our-change-broke (defect B)."""

import importlib.metadata as m
import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import mlx_lm
import run as R

model, tok, md = R.load_engine("models/Nemotron-3.5-Bolt-E4B-4bit")
scen = next(
    s
    for s in json.loads((R.BATTERY / "scenarios.json").read_text())
    if s["id"] == "s09"
)
ids = R.encode(tok, scen["prompt"], chat=True)
out = mlx_lm.generate(model, tok, prompt=ids, max_tokens=1024)
raw = out.strip()
specials = getattr(tok, "all_special_tokens", None) or [
    "<end_of_turn>",
    "<start_of_turn>",
    "</s>",
    "<end>",
]


def clean(t):
    for sp in specials:
        t = t.replace(sp, " ")
    return " ".join(t.split())


text9 = clean(raw)
want = scen["expected"].strip().lower()
graded = clean(R.answer_segment(raw, "none")).lower()
passed = graded == want
rec = {
    "model_id": "nemotron-e4b",
    "wheel": m.version("mlx"),
    "s09": {
        "prompt": scen["prompt"],
        "expected": scen["expected"],
        "thinking_cfg": "none",
        "passed": passed,
        "graded": graded[:300],
        "raw_head": text9[:500],
        "raw_full": text9,
    },
}
json.dump(rec, open("/tmp/ebar_d/nemotron.json", "w"), indent=1)  # noqa: SIM115
print(
    "EBAR-D-NEMOTRON-DONE wheel={} s09_passed={}".format(m.version("mlx"), passed),
    flush=True,
)
