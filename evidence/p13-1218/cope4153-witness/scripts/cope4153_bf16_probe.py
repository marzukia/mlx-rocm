import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

device_name, repo_arg, model_src, hidden_arg, out_arg = sys.argv[1:]
repo = Path(repo_arg).resolve()
hidden_path = Path(hidden_arg)
out_dir = Path(out_arg).resolve()
os.chdir(repo)
sys.path.insert(0, str(repo / "harness"))

import mlx.core as mx

device = mx.gpu if device_name == "gpu" else mx.cpu
mx.set_default_device(device)
print(
    "R43_DEVICE_STAMP "
    + json.dumps(
        {"requested": device_name, "default_device": str(mx.default_device())}
    ),
    flush=True,
)

import f32_logits
import run as R

model, tok, model_dir = R.load_engine(model_src)
states = [
    state
    for state in f32_logits._state.values()
    if state.get("ref") is not None and state["ref"]() is not None
]
if len(states) != 1:
    raise RuntimeError(f"expected one f32-logits state, got {len(states)}")
state = states[0]
holder = state["lm_holder"]
state["cache"].clear()
f32_logits._state.clear()
mx.clear_cache()

calls = []
original_dequantize = mx.dequantize
original_matmul = mx.matmul


def device_of(value):
    try:
        return str(value.__dlpack_device__())
    except Exception:  # noqa: BLE001
        return "unknown"


def counted_dequantize(*args, **kwargs):
    output = original_dequantize(*args, **kwargs)
    calls.append(
        {
            "op": "mx.dequantize",
            "default_device": str(mx.default_device()),
            "input_device": device_of(args[0]),
            "output_device": device_of(output),
            "output_dtype": str(output.dtype),
        }
    )
    return output


def counted_matmul(*args, **kwargs):
    output = original_matmul(*args, **kwargs)
    calls.append(
        {
            "op": "mx.matmul",
            "default_device": str(mx.default_device()),
            "input_device": device_of(args[0]),
            "output_device": device_of(output),
            "output_dtype": str(output.dtype),
        }
    )
    return output


mx.dequantize = counted_dequantize
mx.matmul = counted_matmul
hidden = mx.array(np.load(hidden_path), dtype=mx.float64)
weight = holder.weight
scales = getattr(holder, "scales", None)
biases = getattr(holder, "biases", None)
bias = getattr(holder, "bias", None)
softcap = state.get("softcap")
group_size = getattr(holder, "group_size", 32)
bits = getattr(holder, "bits", None)
mode = getattr(holder, "mode", "affine")
vocab_size = weight.shape[0]
reference = np.empty(vocab_size, dtype=np.float64)
chunk_size = 8192
for start in range(0, vocab_size, chunk_size):
    end = min(start + chunk_size, vocab_size)
    if weight.dtype == mx.uint32:
        weight_chunk = mx.dequantize(
            weight[start:end],
            scales[start:end],
            biases[start:end] if biases is not None else None,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float64,
        )
    else:
        weight_chunk = weight[start:end].astype(mx.float64)
    weight_chunk = weight_chunk.astype(mx.bfloat16).astype(mx.float64)
    reference_chunk = mx.matmul(hidden, weight_chunk.T)
    if bias is not None:
        reference_chunk = reference_chunk + bias[start:end].astype(mx.float64)
    if softcap is not None:
        reference_chunk = mx.tanh(reference_chunk / softcap) * softcap
    mx.eval(reference_chunk)
    reference[start:end] = np.array(reference_chunk).reshape(-1)
    mx.clear_cache()

np.save(out_dir / "reference_f64.npy", reference)
dequantize_calls = [call for call in calls if call["op"] == "mx.dequantize"]
matmul_calls = [call for call in calls if call["op"] == "mx.matmul"]
summary = {
    "requested_device": device_name,
    "default_device": str(mx.default_device()),
    "python_dequantize_call_count": len(dequantize_calls),
    "python_matmul_call_count": len(matmul_calls),
    "dequantize_devices": sorted({call["output_device"] for call in dequantize_calls}),
    "matmul_devices": sorted({call["output_device"] for call in matmul_calls}),
    "call_examples": calls[:4],
    "engine_qmm_python_dequantize_call_count": 0,
    "engine_qmm_note": "The ROCm QMM path uses C++ affine_dequantize; this probe instruments the Python reference projection.",
}
print("R43_CALL_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


result = {
    "device_summary": summary,
    "model_src": str(model_dir),
    "repo_head": subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip(),
    "wheel_so_md5": md5(Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"),
    "hidden_md5": md5(hidden_path),
    "reference": {
        "dtype": "float64",
        "weight_round_dtype": "bfloat16",
        "vocab_shape": [vocab_size],
        "chunk_size": chunk_size,
        "op": "mx.dequantize(float64) -> bf16 round -> cast float64 + chunked mx.matmul(float64,float64)",
    },
}
(out_dir / "result.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
print("R43_REFERENCE_SAVED " + str(out_dir / "reference_f64.npy"), flush=True)
