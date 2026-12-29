#!/usr/bin/env python3
"""W4 repro B: the s09 failures (gemma + nemotron) - minimal repro at the
battery conditions (the chat-templated s09 prompt, mlx_lm.generate
max_tokens=1024, the gate3 clean + answer_segment grading with the
gauntlet's thinking cfg). One model per process (the battery discipline).
argv: model_id model_src thinking_cfg"""

import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import mlx_lm
import run as R

model_id, model_src, thinking = sys.argv[1], sys.argv[2], sys.argv[3]
scen = next(
    s
    for s in json.loads((R.BATTERY / "scenarios.json").read_text())
    if s["id"] == "s09"
)
model, tok, md = R.load_engine(model_src)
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


text = clean(raw)
want = scen["expected"].strip().lower()
graded = clean(R.answer_segment(raw, thinking)).lower()
passed = graded == want
print(
    "REPRO-B {}: prompt={!r} expected={!r} passed={} thinking={}".format(
        model_id, scen["prompt"], scen["expected"], passed, thinking
    ),
    flush=True,
)
print(f"REPRO-B {model_id} RAW-HEAD: {text[:500]!r}", flush=True)
print(f"REPRO-B {model_id} GRADED: {graded[:300]!r}", flush=True)
print("REPRO-B-DONE", flush=True)
