import json
import os
import sys
from pathlib import Path

import numpy as np

repo = Path("<HOME>/r47-onewheel-worktree")
os.chdir(repo)
sys.path.insert(0, str(repo / "harness"))
import mlx.core as mx

mx.set_default_device(mx.cpu)
import f32_logits
import run as R

model, tok, model_dir = R.load_engine("<HOME>/models/Phi-4-mini-instruct-q8full")
states = [
    s
    for s in f32_logits._state.values()
    if s.get("ref") is not None and s["ref"]() is not None
]
state = states[0]
holder = state["lm_holder"]
state["cache"].clear()
f32_logits._state.clear()
mx.clear_cache()
hidden_np = np.load("/var/tmp/cope4153-hidden.npy").astype(np.float64)
hidden = mx.array(hidden_np, dtype=mx.float64)
reference = np.load("/var/tmp/r53-witness-guard-1958964/reference_f64.npy")
weight = holder.weight
scales = holder.scales
biases = getattr(holder, "biases", None)
bias = getattr(holder, "bias", None)
softcap = state.get("softcap")
group_size = getattr(holder, "group_size", 32)
bits = getattr(holder, "bits", None)
mode = getattr(holder, "mode", "affine")


def dequant(row):
    if weight.dtype == mx.uint32:
        return mx.dequantize(
            weight[row : row + 1],
            scales[row : row + 1],
            biases[row : row + 1] if biases is not None else None,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float64,
        )
    return weight[row : row + 1].astype(mx.float64)


def finish(chunk, row):
    if bias is not None:
        chunk = chunk + bias[row : row + 1].astype(mx.float64)
    if softcap is not None:
        chunk = mx.tanh(chunk / softcap) * softcap
    return chunk


best = None
rows = np.argsort(np.abs(reference))[:64]
for row_value in rows:
    row = int(row_value)
    wc = dequant(row)
    w = np.array(wc)[0]
    scores = np.abs(w * hidden_np.reshape(-1))
    cols = np.argsort(scores)[-4:]
    base = finish(mx.matmul(hidden, wc.T), row)
    base_value = float(np.array(base).reshape(-1)[0])
    for col_value in cols:
        col = int(col_value)
        if w[col] == 0:
            continue
        perturbed = w.copy()
        perturbed[col] = np.nextafter(
            perturbed[col], np.inf if perturbed[col] >= 0 else -np.inf
        )
        bad_wc = mx.array(perturbed.reshape(1, -1), dtype=mx.float64)
        bad = finish(mx.matmul(hidden, bad_wc.T), row)
        bad_value = float(np.array(bad).reshape(-1)[0])
        if bad_value != base_value:
            candidate = {
                "row": row,
                "col": col,
                "baseline": base_value,
                "perturbed": bad_value,
                "difference": bad_value - base_value,
                "original_f64": float(w[col]),
                "perturbed_f64": float(perturbed[col]),
            }
            if best is None or abs(candidate["difference"]) > abs(best["difference"]):
                best = candidate
                print("R53_BAD_CANDIDATE", json.dumps(candidate), flush=True)
                Path("/var/tmp/r53-bad-candidate.json").write_text(
                    json.dumps(candidate) + "\n"
                )
print("R53_BAD_SEARCH_DONE", json.dumps(best), flush=True)
