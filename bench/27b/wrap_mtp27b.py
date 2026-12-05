#!/usr/bin/env python3
"""t3297 leg-B: MTP 27B K=3 wrapper.

Injects the tree's patched models/qwen3_5.py (MTP_INJECT_PATCH + PRENORM_PATCH +
FUSE_BRANCH_PATCH lineage) into sys.modules as mlx_lm.models.qwen3_5 BEFORE the
bench driver runs, so mlx_lm.load() (importlib.import_module) resolves the
patched model. The vehicle venv/wheel is untouched (no file writes into the
venv). Then runpy-runs the in-tree bench driver (bench/k2arm-pinned.py) and
prints the wheel-peak memory + round wall.

Env (set by the runner):
  MTP_MODEL   model dir (config + weights + model-mtp-4bit.safetensors sidecar)
  MTP6_PROMPT the 4096-token prompt text (p4096.txt)
  MLX_MTP     3 = the in-vehicle record protocol (3-token verify batch) / 4 = true K=3 (3 drafts, S=4)
  MTP6_PREFILL_FILL=1, MTP_4BIT=1 (quantized drafter built at model init; the
  sidecar's mtp.* keys arrive through the stock load() glob + the patched
  sanitize retention), MTP_MAX_TOKENS=256
  TREE_Q5     path to the tree's models/qwen3_5.py
  BENCH_PY    path to bench/k2arm-pinned.py
"""

import hashlib
import importlib
import importlib.util
import json
import os
import runpy
import sys
import time

import mlx.core as mx

TREE_Q5 = os.environ["TREE_Q5"]
BENCH_PY = os.environ["BENCH_PY"]

import mlx_lm.models  # noqa: E402,F401  (parent package must be importable)

spec = importlib.util.spec_from_file_location("mlx_lm.models.qwen3_5", TREE_Q5)
mod = importlib.util.module_from_spec(spec)
sys.modules["mlx_lm.models.qwen3_5"] = mod
spec.loader.exec_module(mod)

with open(TREE_Q5, "rb") as f:
    md5 = hashlib.md5(f.read()).hexdigest()
print(
    "INJECT_OK md5={} MTPModule={} GDN_FUSE_CALLS_counter={}".format(
        md5, hasattr(mod, "MTPModule"), hasattr(mod, "GDN_FUSE_CALLS")
    ),
    flush=True,
)

# Cheap liveness (CPU-visible, no eval): the patched module's config class must
# parse the 27B text_config and expose the MTP fields; the sidecar key layout
# must be the QuantizedLinear direct-name class (no .qweight suffix).
with open(os.path.join(os.environ["MTP_MODEL"], "config.json")) as _cf:
    c = json.load(_cf)
tc = c.get("text_config", c)
args = mod.TextModelArgs.from_dict(tc)
print(
    "CFG_OK mtp_n={} n_layers={} hidden={}".format(
        getattr(args, "mtp_num_hidden_layers", "?"), args.num_hidden_layers, args.hidden_size
    ),
    flush=True,
)

import safetensors as st  # noqa: E402

_side = os.environ.get("MTP4_SIDECAR") or os.path.join(
    os.environ["MTP_MODEL"], "model-mtp-4bit.safetensors"
)  # explicit named default + override, no glob (the 9B side-car incident fix, 12-02)
with st.safe_open(_side, "numpy") as f:
    sk = list(f.keys())
print(
    "SIDECAR_OK n={:d} suffix_qweight={:d} first={} last={}".format(
        len(sk), sum(k.endswith(".qweight") for k in sk), sk[0], sk[-1]
    ),
    flush=True,
)

t0 = time.time()
os.environ["T3297_NEED_HIDDEN"] = "1"  # injected model supports return_hidden
runpy.run_path(BENCH_PY, run_name="__main__")
print(
    f"WRAP wall={time.time() - t0:.1f} PEAK_MEM_GB={mx.get_peak_memory() / 1e9:.3f} "
    f"ACTIVE_GB={mx.get_active_memory() / 1e9:.3f} CACHE_GB={mx.get_cache_memory() / 1e9:.3f}",
    flush=True,
)
