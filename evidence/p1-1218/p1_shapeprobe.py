import os
import sys

os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R

model, tok, md = R.load_engine("models/Phi-4-mini-instruct-q8full")
l0 = model.layers[0]
a = l0.self_attn
print("L0 children:", a.children())
for name, m in [
    ("q", a.get("q_proj")),
    ("k", a.get("k_proj")),
    ("v", a.get("v_proj")),
    ("o", a.get("o_proj")),
    ("gate", l0.mlp.get("gate_proj")),
    ("up", l0.mlp.get("up_proj")),
    ("down", l0.mlp.get("down_proj")),
    ("gate_up", l0.mlp.get("gate_up_proj")),
    ("qkv", a.get("qkv_proj")),
]:
    if m is None:
        continue
    w = m.weight
    print(
        name,
        "bits=",
        getattr(m, "bits", None),
        "gs=",
        getattr(m, "group_size", None),
        "w.shape=",
        tuple(w.shape),
        "w.dtype=",
        w.dtype,
        "scales.shape=",
        tuple(m.scales.shape),
        "scales.dtype=",
        m.scales.dtype,
    )
