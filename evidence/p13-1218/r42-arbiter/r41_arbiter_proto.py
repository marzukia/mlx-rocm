#!/usr/bin/env python3
"""Prototype for Cloudy's CPU-only R41 numerical arbiter."""

import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: script REPO MODEL_SRC COLD_NPY ROUTED_NPY")
    repo, model_src, cold_path, routed_path = sys.argv[1:]
    repo = Path(repo).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    import f32_logits
    import mlx.nn as nn
    import run as R
    from mlx_lm.generate import generate_step

    def dense_qlinear_call(self, inputs):
        weight = mx.dequantize(
            self.weight,
            self.scales,
            self.get("biases"),
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            dtype=mx.float32,
        )
        output = mx.matmul(inputs, weight.T)
        if "bias" in self:
            output = output + self.bias
        return output

    nn.QuantizedLinear.__call__ = dense_qlinear_call

    def manual_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
        if hasattr(cache, "bits"):
            raise RuntimeError("quantized KV cache is not used in this CPU arbiter")
        repeats = queries.shape[1] // keys.shape[1]
        if repeats > 1:
            keys = mx.repeat(keys, repeats, axis=1)
            values = mx.repeat(values, repeats, axis=1)
        scores = mx.matmul(queries, keys.transpose(0, 1, 3, 2)) * scale
        if isinstance(mask, str) and mask == "causal":
            query_length, key_length = scores.shape[-2:]
            query_indices = mx.arange(key_length - query_length, key_length)
            key_indices = mx.arange(key_length)
            mask = query_indices[:, None] >= key_indices[None]
        if mask is not None:
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        probabilities = mx.softmax(scores, axis=-1, precise=True)
        return mx.matmul(probabilities, values)

    import mlx_lm.models.phi3 as phi3

    phi3.scaled_dot_product_attention = manual_sdpa
    original_block_call = phi3.TransformerBlock.__call__

    def evaluated_block_call(self, *args, **kwargs):
        output = original_block_call(self, *args, **kwargs)
        mx.eval(output)
        mx.clear_cache()
        return output

    phi3.TransformerBlock.__call__ = evaluated_block_call
    model, tok, model_dir = R.load_engine(model_src)
    states = [
        state
        for state in f32_logits._state.values()
        if state.get("ref") is not None and state["ref"]() is not None
    ]
    if len(states) != 1:
        raise RuntimeError("expected one f32-logits state, got %d" % len(states))
    state = states[0]
    inner = state["inner"]
    holder = state["lm_holder"]
    original_call = inner.__class__.__call__
    records = []

    def capture_call(self, inputs, cache=None, **kwargs):
        offsets = [getattr(item, "offset", None) for item in (cache or [])]
        output = original_call(self, inputs, cache=cache, **kwargs)
        mx.eval(output)
        records.append(
            {
                "input_shape": list(inputs.shape),
                "cache_offsets": offsets,
                "hidden": np.array(output),
            }
        )
        return output

    inner.__class__.__call__ = capture_call
    try:
        text = (repo / "harness/battery/identity_prompt.txt").read_text()
        full_ids = R.encode(tok, text, chat=True)
        ids = full_ids[:420]
        prompt = mx.array(list(ids), dtype=mx.int32)
        generated = list(generate_step(prompt, model, max_tokens=1))
    finally:
        inner.__class__.__call__ = original_call

    if not records:
        raise RuntimeError("no hidden-state calls captured")
    target_offset = len(ids) - 1
    candidates = [
        record
        for record in records
        if record["input_shape"][1] == 1
        and record["cache_offsets"]
        and all(offset == target_offset for offset in record["cache_offsets"])
    ]
    if not candidates:
        raise RuntimeError("first decode hidden state not captured")
    selected = candidates[0]
    hidden = selected["hidden"]
    print(
        "CAPTURE",
        json.dumps(
            {
                "calls": len(records),
                "records": [
                    {k: v for k, v in record.items() if k != "hidden"}
                    for record in records
                ],
                "selected_input_shape": selected["input_shape"],
                "selected_cache_offsets": selected["cache_offsets"],
                "hidden_shape": list(hidden.shape),
                "generated": generated,
            },
            default=str,
        ),
        flush=True,
    )

    state["cache"].clear()
    f32_logits._state.clear()
    mx.clear_cache()
    hidden64 = mx.array(hidden, dtype=mx.float64)
    weight = holder.weight
    scales = getattr(holder, "scales", None)
    biases = getattr(holder, "biases", None)
    group_size = getattr(holder, "group_size", 32)
    bits = getattr(holder, "bits", None)
    mode = getattr(holder, "mode", "affine")
    bias = getattr(holder, "bias", None)
    softcap = state.get("softcap")
    vocab_size = weight.shape[0]
    reference_np = np.empty(vocab_size, dtype=np.float64)
    chunk_size = 8192
    dequant_op = (
        "mx.dequantize(dtype=mx.float64)"
        if weight.dtype == mx.uint32
        else "astype(mx.float64)"
    )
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
        reference_chunk = mx.matmul(hidden64, weight_chunk.T)
        if bias is not None:
            reference_chunk = reference_chunk + bias[start:end].astype(mx.float64)
        if softcap is not None:
            reference_chunk = mx.tanh(reference_chunk / softcap) * softcap
        mx.eval(reference_chunk)
        reference_np[start:end] = np.array(reference_chunk).reshape(-1)
        mx.clear_cache()
    print(
        "REFERENCE_OP",
        dequant_op,
        "+ chunked mx.matmul(float64,float64)",
        "dtype",
        "float64",
        "shape",
        [vocab_size],
        "chunk",
        chunk_size,
        flush=True,
    )

    results = {}
    for label, path in (("cold", cold_path), ("routed", routed_path)):
        path_np = np.load(path).reshape(-1)
        if path_np.shape != reference_np.shape:
            raise RuntimeError(
                "%s shape %s != reference %s"
                % (label, path_np.shape, reference_np.shape)
            )
        delta = np.abs(path_np.astype(np.float64) - reference_np.astype(np.float64))
        results[label] = {
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "fraction_abs_gt_1e-2": float((delta > 1e-2).mean()),
            "within_1e-2_max_abs": bool(delta.max() <= 1e-2),
            "within_1e-2_mean_abs": bool(delta.mean() <= 1e-2),
        }
        print(
            "ARBITER_420", label, json.dumps(results[label], sort_keys=True), flush=True
        )
    print("PROTOTYPE_DONE", json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
