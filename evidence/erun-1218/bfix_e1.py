#!/usr/bin/env python3
"""E1 (cloudy ERROR-BAR+ARM-D ruling 12-18): the llama32 determinism test
on d0af30e - one load, 10 x (id128 + idfull) identity runs; per run: the
stream sha256 + the words-check state (match/mismatch vs the stored pin,
the first-div position). Acceptance: 10/10 bit-identical AND matching
the pin, else the face is UNJUDGED."""

import hashlib
import importlib.metadata as m
import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import run as R

model, tok, md = R.load_engine("mlx-community/Llama-3.2-3B-Instruct-4bit")
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
pin128 = json.loads((R.PINS / "llama32-3b.id128.json").read_text())["tokens"]
pinfull = json.loads((R.PINS / "llama32-3b.idfull.json").read_text())["tokens"]


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


runs = []
for i in range(10):
    s128 = R.identity_run(model, tok, id128_prompt, 512)
    sfull = R.identity_run(model, tok, full_ids, 512)
    runs.append(
        {
            "run": i,
            "id128_sha": hashlib.sha256(json.dumps(s128).encode()).hexdigest()[:16],
            "idfull_sha": hashlib.sha256(json.dumps(sfull).encode()).hexdigest()[:16],
            "id128_match_pin": pin128 == s128,
            "id128_first_div": first_div(pin128, s128),
            "idfull_match_pin": pinfull == sfull,
            "idfull_first_div": first_div(pinfull, sfull),
        }
    )
    print(f"BFIX-E1-STATE {json.dumps(runs[-1])}", flush=True)
rec = {"model_id": "llama32-3b", "wheel": m.version("mlx"), "runs": runs}
json.dump(rec, open("/tmp/bfix/e1b.json", "w"), indent=1)  # noqa: SIM115
print(
    "BFIX-E1-SUMMARY distinct_id128=%d distinct_idfull=%d all_match_pin=%s"  # noqa: UP031
    % (
        len({r["id128_sha"] for r in runs}),
        len({r["idfull_sha"] for r in runs}),
        all(r["id128_match_pin"] and r["idfull_match_pin"] for r in runs),
    ),
    flush=True,
)
