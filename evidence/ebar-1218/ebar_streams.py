#!/usr/bin/env python3
"""(C) streams fix-vs-old: one model per process (the battery discipline).
Both rungs (id128 closed-chat + idfull), 512 gen tokens, the harness
identity_run path. Captures the stream on the CURRENT wheel (the fa1459c
11:49 build when launched by ebar_run.sh) for the diff against the
d0af30e battery streams (banked at reports/w1bat-1218/*.json)."""

import importlib.metadata as m
import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import run as R

model_id, model_src = sys.argv[1], sys.argv[2]
model, tok, md = R.load_engine(model_src)
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
streams = {
    "id128": R.identity_run(model, tok, id128_prompt, 512),
    "idfull": R.identity_run(model, tok, full_ids, 512),
}
out = {
    "model_id": model_id,
    "wheel": m.version("mlx"),
    "streams": streams,
}
json.dump(out, open("/tmp/ebar/streams-" + model_id + ".json", "w"), indent=1)  # noqa: SIM115
print(
    "EBAR-STREAM-DONE "
    + model_id
    + " wheel="
    + m.version("mlx")
    + " id128_n=%d idfull_n=%d" % (len(streams["id128"]), len(streams["idfull"])),  # noqa: UP031
    flush=True,
)
