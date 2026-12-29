#!/usr/bin/env python3
"""W4 repro A: the gemma id128 pos-7 stream break - minimal repro at the
battery conditions (the 128-token closed-chat vector, 512 gen tokens, the
harness gate1 path, the battery's load_engine). Two fresh identity runs
for the determinism check; the idfull leg is the control (it matches the
pin on the same build). The break content: pin[7] vs got[7], decoded."""

import json
import os
import sys

sys.path.insert(0, "$HOME/mlx-rocm/harness")
os.chdir("$HOME/mlx-rocm")
import run as R

model_id, model_src = "gemma-4-e4b", "models/gemma-4-e4b-it-4bit"
model, tok, md = R.load_engine(model_src)
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
pin = json.loads((R.PINS / "gemma-4-e4b.id128.json").read_text())
pint = pin["tokens"]
pinf = json.loads((R.PINS / "gemma-4-e4b.idfull.json").read_text())


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


for run in range(2):
    stream = R.identity_run(model, tok, id128_prompt, 512)
    d = first_div(pint, stream)
    print(
        "REPRO-A run%d: stream_n=%d pin_n=%d first_div=%d pin7=%s got7=%s"  # noqa: UP031
        % (
            run,
            len(stream),
            len(pint),
            d,
            pint[7],
            stream[7] if 7 < len(stream) else None,
        ),
        flush=True,
    )
    try:
        p7 = tok.decode(pint[6:10])
        s7 = tok.decode(stream[6:10])
        print(f"REPRO-A pin 6-10: {p7!r}", flush=True)
        print(f"REPRO-A got 6-10: {s7!r}", flush=True)
        p12 = tok.decode(pint[:14])
        s12 = tok.decode(stream[:14])
        print(f"REPRO-A pin 0-14: {p12!r}", flush=True)
        print(f"REPRO-A got 0-14: {s12!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"REPRO-A decode-err: {e}", flush=True)
    san, notes = R.token_stream_sanity(stream, 512)
    print("REPRO-A run%d sanity: %s notes=%s" % (run, san, notes), flush=True)  # noqa: UP031

stream_f = R.identity_run(model, tok, full_ids, 512)
d_f = first_div(pinf["tokens"], stream_f)
print(
    "REPRO-A idfull control: stream_n=%d pin_n=%d first_div=%d bitmatch=%s"  # noqa: UP031
    % (len(stream_f), len(pinf["tokens"]), d_f, pinf["tokens"] == stream_f),
    flush=True,
)
print(
    "REPRO-A pin provenance: {}".format(
        json.dumps({k: v for k, v in pin.items() if k != "tokens"})
    ),
    flush=True,
)
print("REPRO-A-DONE", flush=True)
