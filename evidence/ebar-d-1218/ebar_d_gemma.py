#!/usr/bin/env python3
"""ARM D (cloudy W4 ruling 12-18): fa1459c on gemma-4-e4b - the id128
stream (the battery's identity_run path, 512 gen tokens) + the s09
scenario (the gate3 path, max_tokens=1024, the graded verdict). One model
load. The stream is diffed (the no-GPU record step) against both the
stored pin and the d0af30e battery stream - the discriminator:
stale-pin vs our-build-moved-words (defect A), old-build-already-broke
vs our-change-broke (defect B)."""

import importlib.metadata as m
import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import mlx_lm
import run as R

model, tok, md = R.load_engine("models/gemma-4-e4b-it-4bit")
text = (R.BATTERY / "identity_prompt.txt").read_text()
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
stream = R.identity_run(model, tok, id128_prompt, 512)
pin = json.loads((R.PINS / "gemma-4-e4b.id128.json").read_text())


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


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
    "model_id": "gemma-4-e4b",
    "wheel": m.version("mlx"),
    "id128_stream": stream,
    "id128_first_div_vs_pin": first_div(pin["tokens"], stream),
    "id128_bitmatch_vs_pin": pin["tokens"] == stream,
    "s09": {
        "prompt": scen["prompt"],
        "expected": scen["expected"],
        "thinking_cfg": "none",
        "passed": passed,
        "graded": graded[:300],
        "raw_head": text9[:500],
    },
}
json.dump(rec, open("/tmp/ebar_d/gemma.json", "w"), indent=1)  # noqa: SIM115
print(
    "EBAR-D-GEMMA-DONE wheel={} id128_div_vs_pin={} id128_bitmatch={} s09_passed={}".format(
        m.version("mlx"),
        first_div(pin["tokens"], stream),
        pin["tokens"] == stream,
        passed,
    ),
    flush=True,
)
