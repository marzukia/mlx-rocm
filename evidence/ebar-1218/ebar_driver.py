#!/usr/bin/env python3
"""W1 battery driver (the 7-face serial scoreboard, the new default d0af30e):
one face per process, the real gauntlet entry, gate1 (the words-checks, both
rungs) + gate2 (both legs) + gate3 (the scenarios). The per-process peak
memory rides the wheel's atexit dump ([rocm-alloc-stats] active_cache_peak).
Serial by construction: one model load per process, the processes run one
after another (no GPU overlap - the overlap-OOM precedent)."""

import json
import os
import sys
import time

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import run as R

model_id, model_src = sys.argv[1], sys.argv[2]
g = json.loads((R.HERE / "gauntlet.json").read_text())
entry = next(m for m in g["models"] if m["id"] == model_id)
t0 = time.time()
model, tok, md = R.load_engine(model_src)
load_s = time.time() - t0
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
streams = {
    "id128": R.identity_run(model, tok, id128_prompt, 512),
    "idfull": R.identity_run(model, tok, full_ids, 512),
}
g1 = R.gate1(
    model,
    tok,
    model_id,
    512,
    set_pin=False,
    chat=True,
    lengths={"id128": 128, "idfull": None},
)
g2 = R.gate2(model, tok, model_id, full_ids, 512, 3)
r3 = R.gate3(model, tok, entry, g.get("scenario_max_tokens", 1024), md)
out = {
    "model_id": model_id,
    "entry": entry,
    "load_s": round(load_s, 1),
    "streams": streams,
    "gate1": g1,
    "gate2": {
        k: g2[k]
        for k in (
            "prefill_tokens",
            "prefill_tok_s",
            "decode_tok_s",
            "ms_per_step",
            "prefill_walls",
            "full_walls",
            "ok",
            "baseline_state",
        )
        if k in g2
    },
    "gate3": r3,
}
json.dump(out, open("/tmp/ebar/" + model_id + ".json", "w"), indent=1)  # noqa: SIM115
print(
    "W1BAT-FACE-DONE "
    + model_id
    + " prefill="
    + str(g2["prefill_tok_s"])
    + " tok/s decode="
    + str(g2["decode_tok_s"])
    + " tok/s",
    flush=True,
)
