#!/usr/bin/env python3
"""Cloudy R41 numerical arbiter, CPU-only, with explicit artifact gates."""

import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CHUNK_SIZE = 8192


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_sha(ids):
    return hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest()


def metrics(left, right):
    left = np.asarray(left).reshape(-1).astype(np.float64)
    right = np.asarray(right).reshape(-1).astype(np.float64)
    if left.shape != right.shape:
        raise RuntimeError(f"metric shape mismatch: {left.shape} != {right.shape}")
    delta = np.abs(left - right)
    return {
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "fraction_abs_gt_1e-2": float((delta > 1e-2).mean()),
        "within_1e-2_max_abs": bool(delta.max() <= 1e-2),
        "within_1e-2_mean_abs": bool(delta.mean() <= 1e-2),
    }


def install_cpu_adapters(mx, nn, phi3):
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

    nn.QuantizedLinear.__call__ = dense_qlinear_call
    phi3.scaled_dot_product_attention = manual_sdpa
    original_block_call = phi3.TransformerBlock.__call__

    def evaluated_block_call(self, *args, **kwargs):
        output = original_block_call(self, *args, **kwargs)
        mx.eval(output)
        mx.clear_cache()
        return output

    phi3.TransformerBlock.__call__ = evaluated_block_call


def reference_projection(mx, holder, state, hidden, output_dir):
    state["cache"].clear()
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
    reference = np.empty(vocab_size, dtype=np.float64)
    dequant_op = (
        "mx.dequantize(dtype=mx.float64)"
        if weight.dtype == mx.uint32
        else "astype(mx.float64)"
    )
    for start in range(0, vocab_size, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, vocab_size)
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
        reference[start:end] = np.array(reference_chunk).reshape(-1)
        mx.clear_cache()
    np.save(output_dir / "reference_f64.npy", reference)
    return reference, {
        "op": dequant_op + " + chunked mx.matmul(float64,float64)",
        "dtype": "float64",
        "vocab_shape": [vocab_size],
        "chunk_size": CHUNK_SIZE,
        "hidden_dtype": "float32 CPU forward; cast to float64 for projection",
    }


def run_arm(
    repo, model_src, n, banked_paths, output_dir, mx, R, f32_logits, generate_step, phi3
):
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tok, model_dir = R.load_engine(model_src)
    states = [
        state
        for state in f32_logits._state.values()
        if state.get("ref") is not None and state["ref"]() is not None
    ]
    if len(states) != 1:
        raise RuntimeError("expected one f32-logits state, got %d" % len(states))  # noqa: UP031
    state = states[0]
    inner = state["inner"]
    holder = state["lm_holder"]
    original_call = inner.__class__.__call__
    records = []
    captured_logits = {}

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

    def capture_logits(_tokens, logits):
        if "array" not in captured_logits:
            mx.eval(logits)
            captured_logits["array"] = np.array(logits)
        return logits

    inner.__class__.__call__ = capture_call
    try:
        text = (repo / "harness/battery/identity_prompt.txt").read_text()
        full_ids = R.encode(tok, text, chat=True)
        if len(full_ids) != 978:
            raise RuntimeError("full prompt length is not 978")
        ids = full_ids[:n]
        prompt = mx.array(list(ids), dtype=mx.int32)
        generated = list(
            generate_step(
                prompt, model, max_tokens=1, logits_processors=[capture_logits]
            )
        )
    finally:
        inner.__class__.__call__ = original_call
    target_offset = n - 1
    candidates = [
        record
        for record in records
        if record["input_shape"][1] == 1
        and record["cache_offsets"]
        and all(offset == target_offset for offset in record["cache_offsets"])
    ]
    if not candidates:
        raise RuntimeError(
            "first decode hidden state not captured at offset %d" % target_offset  # noqa: UP031
        )
    selected = candidates[0]
    hidden = selected["hidden"]
    np.save(output_dir / "hidden_first_decode.npy", hidden)
    if "array" in captured_logits:
        np.save(output_dir / "cpu_logits_f32.npy", captured_logits["array"])
    reference, reference_provenance = reference_projection(
        mx, holder, state, hidden, output_dir
    )
    f32_logits._state.clear()
    mx.clear_cache()
    banked = {}
    missing = []
    for label, path in banked_paths.items():
        path = Path(path)
        if not path.is_file():
            missing.append(str(path))
            continue
        banked[label] = {
            "path": str(path),
            "md5": md5_file(path),
            "metrics_vs_f64": metrics(np.load(path), reference),
        }
    cpu_metrics = (
        metrics(captured_logits["array"], reference) if captured_logits else None
    )
    if len(banked) == 2 and all(
        item["metrics_vs_f64"]["within_1e-2_max_abs"] for item in banked.values()
    ):
        ordered = sorted(
            banked.items(), key=lambda item: item[1]["metrics_vs_f64"]["max_abs"]
        )
        read = (
            "ROUTED_CLOSER_WMMA_TRUE_QUANTIZED_INACCURATE"
            if ordered[0][0] == "routed"
            else "COLD_CLOSER_DEQUANT_ROUTE_DEFECT"
        )
    elif len(banked) == 2:
        read = "F64_RECONSTRUCTION_NOT_SAME_JOB"
    elif len(banked) == 1:
        read = "ONLY_ONE_BANKED_PATH_AVAILABLE"
    else:
        read = "MISSING_BANKED_LOGITS"
    result = {
        "arm": n,
        "status": "COMPLETE_WITH_MISSING_BANKED_ARTIFACTS" if missing else "COMPLETE",
        "read": read,
        "repo_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "model_src": str(model_dir),
        "wheel_so_md5": md5_file(
            Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
        ),
        "device": str(mx.default_device()),
        "full_prompt_sha256": prompt_sha(full_ids),
        "arm_prompt_sha256": prompt_sha(ids),
        "target_cache_offset": target_offset,
        "capture": {
            "calls": len(records),
            "records": [
                {key: value for key, value in record.items() if key != "hidden"}
                for record in records
            ],
            "selected_input_shape": selected["input_shape"],
            "selected_cache_offsets": selected["cache_offsets"],
        },
        "generated_tokens": [int(item[0]) for item in generated],
        "reference": reference_provenance,
        "cpu_logits_vs_f64": cpu_metrics,
        "banked": banked,
        "missing_artifacts": missing,
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "ARBITER_ARM %d status=%s read=%s" % (n, result["status"], read),  # noqa: UP031
        "REFERENCE_OP %s dtype=%s chunk=%d"  # noqa: UP031
        % (reference_provenance["op"], reference_provenance["dtype"], CHUNK_SIZE),
    ]
    for label, item in banked.items():
        lines.append(
            "ARBITER_%d %s %s"  # noqa: UP031
            % (n, label, json.dumps(item["metrics_vs_f64"], sort_keys=True))
        )
    if cpu_metrics is not None:
        lines.append(
            "CPU_LOGITS_VS_F64 %d %s" % (n, json.dumps(cpu_metrics, sort_keys=True))  # noqa: UP031
        )
    for path in missing:
        lines.append(f"MISSING_ARTIFACT {path}")
    (output_dir / "session.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return result


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: script REPO MODEL_SRC OUT_DIR")
    repo, model_src, out_dir = (
        Path(sys.argv[1]).resolve(),
        sys.argv[2],
        Path(sys.argv[3]).resolve(),
    )
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    import f32_logits
    import run as R
    from mlx_lm.generate import generate_step
    from mlx_lm.models import phi3

    from mlx import nn

    install_cpu_adapters(mx, nn, phi3)
    out_dir.mkdir(parents=True, exist_ok=True)
    banked_420 = {
        "cold": "<HOME>/tmp-r29/r41b-quant-cold/raw/logits_arm420.npy",
        "routed": "<HOME>/tmp-r29/r41b-quant-routed/raw/logits_arm420.npy",
    }
    banked_978 = {
        "control": "<HOME>/tmp-r29/r41a1-control/raw/logits_arm978.npy",
        "corrected": "<HOME>/tmp-r29/r41b-control-978/raw/logits_arm978.npy",
    }
    results = []
    for n, paths in ((420, banked_420), (978, banked_978)):
        results.append(
            run_arm(
                repo,
                model_src,
                n,
                paths,
                out_dir / ("arm%d" % n),  # noqa: UP031
                mx,
                R,
                f32_logits,
                generate_step,
                phi3,
            )
        )
        gc.collect()
        mx.clear_cache()
    (out_dir / "summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    print(
        "ARBITER_DONE",
        json.dumps(
            [
                {"arm": item["arm"], "status": item["status"], "read": item["read"]}
                for item in results
            ],
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
