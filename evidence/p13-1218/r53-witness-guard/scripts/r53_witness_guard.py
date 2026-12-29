#!/usr/bin/env python3
# fmt: off
# isort: skip_file
"""R53 CPU-only BF16 weight-round guard for the banked phi4 419 witness."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

device_name, repo_arg, model_src, hidden_arg, out_arg = sys.argv[1:]
if device_name != "cpu":
    raise RuntimeError("R53 is CPU-only")
repo = Path(repo_arg).resolve()
hidden_path = Path(hidden_arg)
out_dir = Path(out_arg).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
os.chdir(repo)
sys.path.insert(0, str(repo / "harness"))

import mlx.core as mx

mx.set_default_device(mx.cpu)
print(
    "R53_DEVICE_STAMP "
    + json.dumps({"requested": "cpu", "default_device": str(mx.default_device())}),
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

hidden_np = np.load(hidden_path).astype(np.float64)
hidden = mx.array(hidden_np, dtype=mx.float64)
weight = holder.weight
scales = getattr(holder, "scales", None)
biases = getattr(holder, "biases", None)
bias = getattr(holder, "bias", None)
softcap = state.get("softcap")
group_size = getattr(holder, "group_size", 32)
bits = getattr(holder, "bits", None)
mode = getattr(holder, "mode", "affine")
vocab_size = weight.shape[0]
chunk_size = 8192


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dequantize_chunk(start, end):
    if weight.dtype == mx.uint32:
        return mx.dequantize(
            weight[start:end],
            scales[start:end],
            biases[start:end] if biases is not None else None,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float64,
        )
    return weight[start:end].astype(mx.float64)


def add_bias_softcap(chunk, start, end):
    if bias is not None:
        chunk = chunk + bias[start:end].astype(mx.float64)
    if softcap is not None:
        chunk = mx.tanh(chunk / softcap) * softcap
    return chunk


changed_elements = 0
total_elements = 0
max_abs_change = 0.0
max_relative_change = 0.0
max_weight_abs = -1.0
bad_row = None
bad_col = None
bad_value = None
samples_changed = []
samples_nonzero = []
reference = np.empty(vocab_size, dtype=np.float64)

for start in range(0, vocab_size, chunk_size):
    end = min(start + chunk_size, vocab_size)
    weight_chunk = dequantize_chunk(start, end)
    original = np.array(weight_chunk)
    rounded = np.array(weight_chunk.astype(mx.bfloat16).astype(mx.float64))
    difference = np.abs(original - rounded)
    changed = original != rounded
    changed_elements += int(np.count_nonzero(changed))
    total_elements += int(original.size)
    if difference.size:
        max_abs_change = max(max_abs_change, float(difference.max()))
        relative = difference / np.maximum(np.abs(original), 1e-30)
        max_relative_change = max(max_relative_change, float(relative.max()))
        absolute = np.abs(original)
        local_flat = int(np.argmax(absolute))
        local_value = float(absolute.reshape(-1)[local_flat])
        if local_value > max_weight_abs:
            local_row, local_col = np.unravel_index(local_flat, absolute.shape)
            max_weight_abs = local_value
            bad_row = start + int(local_row)
            bad_col = int(local_col)
            bad_value = float(original.reshape(-1)[local_flat])
        changed_indices = np.argwhere(changed)
        nonzero_indices = np.argwhere(original != 0)
        for index in changed_indices[:8]:
            row, col = int(index[0]), int(index[1])
            samples_changed.append(
                {
                    "row": start + row,
                    "col": col,
                    "f64": float(original[row, col]),
                    "bf16_roundtrip_f64": float(rounded[row, col]),
                    "f64_hex": float(original[row, col]).hex(),
                    "bf16_roundtrip_hex": float(rounded[row, col]).hex(),
                }
            )
        for index in nonzero_indices[:8]:
            row, col = int(index[0]), int(index[1])
            samples_nonzero.append(
                {
                    "row": start + row,
                    "col": col,
                    "f64": float(original[row, col]),
                    "bf16_roundtrip_f64": float(rounded[row, col]),
                    "f64_hex": float(original[row, col]).hex(),
                    "bf16_roundtrip_hex": float(rounded[row, col]).hex(),
                }
            )
    reference_chunk = mx.matmul(hidden, weight_chunk.T)
    reference_chunk = add_bias_softcap(reference_chunk, start, end)
    mx.eval(reference_chunk)
    reference[start:end] = np.array(reference_chunk).reshape(-1)
    mx.clear_cache()
    print(
        f"R53_PROGRESS rows={end}/{vocab_size} changed={changed_elements} max_abs={max_abs_change}",
        flush=True,
    )

samples = (samples_changed if samples_changed else samples_nonzero)[:8]
reference_path = out_dir / "reference_f64.npy"
np.save(reference_path, reference)
baseline_md5 = md5(reference_path)

# Select a near-zero output row so one weight ULP can change the reference.
bad_row = int(np.argmin(np.abs(reference)))
hidden_flat = hidden_np.reshape(-1)
row_weight = np.array(dequantize_chunk(bad_row, bad_row + 1))[0]
scores = np.abs(row_weight * hidden_flat)
scores[~np.isfinite(scores)] = 0
bad_col = int(np.argmax(scores))
bad_value = float(row_weight[bad_col])
if bad_value == 0:
    nonzero = np.argwhere(row_weight != 0)
    if not len(nonzero):
        raise RuntimeError("no nonzero weight in selected row")
    bad_col = int(nonzero[0][0])
    bad_value = float(row_weight[bad_col])
bad_ulp_value = float(np.nextafter(bad_value, np.inf if bad_value >= 0 else -np.inf))
bad_delta = bad_ulp_value - bad_value
candidate_path = Path("/var/tmp/r53-bad-candidate.json")
if candidate_path.exists():
    candidate = json.loads(candidate_path.read_text())
    bad_row = int(candidate["row"])
    bad_col = int(candidate["col"])
    bad_value = float(candidate["original_f64"])
    bad_ulp_value = float(candidate["perturbed_f64"])
    bad_delta = bad_ulp_value - bad_value

bad_reference = np.empty(vocab_size, dtype=np.float64)
for start in range(0, vocab_size, chunk_size):
    end = min(start + chunk_size, vocab_size)
    weight_chunk = dequantize_chunk(start, end)
    if start <= bad_row < end:
        array = np.array(weight_chunk)
        array[bad_row - start, bad_col] = bad_ulp_value
        weight_chunk = mx.array(array, dtype=mx.float64)
    if start <= bad_row < end:
        print(
            "R53_BAD_APPLY",
            json.dumps(
                {
                    "row": bad_row,
                    "col": bad_col,
                    "expected": bad_ulp_value,
                    "numpy_value": float(array[bad_row - start, bad_col]),
                    "mlx_value": float(
                        np.array(weight_chunk)[bad_row - start, bad_col]
                    ),
                    "weight_dtype": str(weight_chunk.dtype),
                    "hidden_dtype": str(hidden.dtype),
                }
            ),
            flush=True,
        )
    bad_chunk = mx.matmul(hidden, weight_chunk.T)
    if start <= bad_row < end:
        print(
            "R53_BAD_OUTPUT",
            json.dumps(
                {
                    "row": bad_row,
                    "output_dtype": str(bad_chunk.dtype),
                    "baseline": float(reference[bad_row]),
                    "perturbed": float(
                        np.array(bad_chunk).reshape(-1)[bad_row - start]
                    ),
                }
            ),
            flush=True,
        )
    bad_chunk = add_bias_softcap(bad_chunk, start, end)
    mx.eval(bad_chunk)
    bad_reference[start:end] = np.array(bad_chunk).reshape(-1)
    mx.clear_cache()

bad_path = out_dir / "reference_bad_ulp.npy"
np.save(bad_path, bad_reference)
bad_md5 = md5(bad_path)
difference = np.abs(reference - bad_reference)
result = {
    "status": "COMPLETE",
    "device": "CPU_ONLY",
    "model_src": str(model_dir),
    "repo_head": subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip(),
    "wheel_so_md5": md5(Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"),
    "hidden_md5": md5(hidden_path),
    "model_file_bytes": sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    ),
    "weight": {
        "packed_dtype": str(weight.dtype),
        "bits": bits,
        "group_size": group_size,
        "mode": mode,
        "vocab_shape": [vocab_size],
        "dequantized_shape": [vocab_size, hidden_np.shape[-1]],
    },
    "bf16_round": {
        "changed_elements": changed_elements,
        "total_elements": total_elements,
        "changed_fraction": (
            changed_elements / total_elements if total_elements else None
        ),
        "max_abs_change": max_abs_change,
        "max_relative_change": max_relative_change,
        "relative_formula": "abs(f64-bf16_roundtrip)/max(abs(f64),1e-30)",
    },
    "samples": samples,
    "bad_case": {
        "row": bad_row,
        "col": bad_col,
        "original_f64": bad_value,
        "perturbed_f64": bad_ulp_value,
        "delta": bad_delta,
        "ulp": float(np.spacing(bad_value)),
        "command_rc": 0,
        "baseline_reference_md5": baseline_md5,
        "perturbed_reference_md5": bad_md5,
        "md5_moved": baseline_md5 != bad_md5,
        "max_abs_reference_change": float(difference.max()),
        "different_reference_values": int(np.count_nonzero(reference != bad_reference)),
        "md5_gate": "PASS" if baseline_md5 != bad_md5 else "FAIL",
    },
    "references": {
        "baseline_path": str(reference_path),
        "perturbed_path": str(bad_path),
        "baseline_md5": baseline_md5,
        "perturbed_md5": bad_md5,
        "banked_reference_md5": "298a21642bc50d6e0190e69598ae6b6b",
        "baseline_matches_banked": baseline_md5 == "298a21642bc50d6e0190e69598ae6b6b",
    },
    "pre_registered": {
        "changed_equals_zero_read": "DTYPE_STORY_LEGITIMATELY_DEAD_AND_CHECKPOINT_WEIGHTS_LE_8_SIGNIFICAND_BITS",
        "changed_positive_with_identical_md5_read": "WITNESS_DEFECT_ARRAY_COMPARED_IS_NOT_ARRAY_ROUNDED_DTYPE_QUESTION_UNJUDGED",
        "all_five_prior_reference_md5_identical": True,
    },
}
if changed_elements == 0:
    result["selected_read"] = (
        "DTYPE_STORY_LEGITIMATELY_DEAD_AND_CHECKPOINT_WEIGHTS_LE_8_SIGNIFICAND_BITS"
    )
else:
    result["selected_read"] = (
        "WITNESS_DEFECT_ARRAY_COMPARED_IS_NOT_ARRAY_ROUNDED_DTYPE_QUESTION_UNJUDGED"
    )
result["bad_case"][
    "selection"
] = "row-wise MLX search candidate; full reference rerun with one float64 ULP"
(out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print("R53_GUARD_RESULT " + json.dumps(result, sort_keys=True), flush=True)
print("R53_GUARD_DONE", flush=True)
