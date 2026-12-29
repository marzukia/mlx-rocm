#!/usr/bin/env python3
"""E2 (cloudy ERROR-BAR+ARM-D ruling 12-18): fa1459c llama32 x3 streams
(one load, 3 x (id128 + idfull)) - the build-specific-vs-universal
discriminator: the streams are diffed (the no-GPU record step) against
the d0af30e round-1 + round-2 streams and the stored pin."""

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
for i in range(3):
    s128 = R.identity_run(model, tok, id128_prompt, 512)
    sfull = R.identity_run(model, tok, full_ids, 512)
    runs.append(
        {
            "run": i,
            "id128_sha": hashlib.sha256(json.dumps(s128).encode()).hexdigest()[:16],
            "idfull_sha": hashlib.sha256(json.dumps(sfull).encode()).hexdigest()[:16],
            "id128_stream": s128,
            "idfull_stream": sfull,
            "id128_match_pin": pin128 == s128,
            "id128_first_div": first_div(pin128, s128),
            "idfull_match_pin": pinfull == sfull,
            "idfull_first_div": first_div(pinfull, sfull),
        }
    )
    print(
        "ERUN-E2-STATE {}".format(
            json.dumps({k: v for k, v in runs[-1].items() if not k.endswith("_stream")})
        ),
        flush=True,
    )
rec = {"model_id": "llama32-3b", "wheel": m.version("mlx"), "runs": runs}
json.dump(rec, open("/tmp/erun/e2.json", "w"), indent=1)  # noqa: SIM115
print(
    "ERUN-E2-SUMMARY distinct_id128=%d distinct_idfull=%d all_match_pin=%s"  # noqa: UP031
    % (
        len({r["id128_sha"] for r in runs}),
        len({r["idfull_sha"] for r in runs}),
        all(r["id128_match_pin"] and r["idfull_match_pin"] for r in runs),
    ),
    flush=True,
)
