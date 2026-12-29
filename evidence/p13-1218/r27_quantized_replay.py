#!/usr/bin/env python3
"""ROUND 27: one real-weight quantized or dense-reference arm per process."""

import hashlib
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R
from mlx.utils import tree_flatten

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
WEIGHT_PREFIXES = {
    0: "model.layers.0.self_attn.o_proj",
    1: "model.layers.0.mlp.down_proj",
    2: "model.layers.0.self_attn.qkv_proj",
    3: "model.layers.0.mlp.gate_up_proj",
}
CURRENT_CLASS = "unknown"
CURRENT_ARM = "unknown"


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def bytes_for(shape):
    count = 1
    for dimension in shape:
        count *= dimension
    return count * 2


def memory():
    return {
        "active_bytes": mx.get_active_memory(),
        "peak_bytes": mx.get_peak_memory(),
        "cache_bytes": mx.get_cache_memory(),
    }


def output_path(out, class_index, arm):
    return out / (f"class_{class_index}_{arm}.json")


def main():
    global CURRENT_CLASS, CURRENT_ARM
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: r27_quantized_replay.py SHAPE_JSON POSITION ARM OUT_DIR"
        )
    shape_path, position_text, arm, out_dir = sys.argv[1:]
    if arm not in {"dense_ref", "quantized_q4", "quantized_q4_default"}:
        raise RuntimeError(f"unsupported arm {arm}")
    position = int(position_text)
    shape = json.loads(Path(shape_path).read_text())
    canonical = json.dumps(
        shape["classes"], sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != shape["shape_list_digest_sha256"]:
        raise RuntimeError("shape-list digest mismatch")
    ordered = sorted(
        enumerate(shape["classes"]),
        key=lambda item: item[1]["M"] * item[1]["N"] * item[1]["K"],
    )
    if position >= len(ordered):
        raise RuntimeError("smoke position out of range")
    class_index, row = ordered[position]
    CURRENT_CLASS = class_index
    CURRENT_ARM = arm
    if row["dt"] != 14 or row["batch"] != 1:
        raise RuntimeError("unsupported class dtype or batch")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    model_src = os.environ.get("R27_MODEL_SRC", "")
    if not model_src:
        raise RuntimeError("R27_MODEL_SRC is required")
    model, _tokenizer, model_dir = R.load_engine(model_src)
    memory_after_load = memory()
    params = dict(tree_flatten(model.parameters()))
    prefix = WEIGHT_PREFIXES[class_index]
    try:
        packed = params[prefix + ".weight"]
        scales = params[prefix + ".scales"]
        biases = params[prefix + ".biases"]
    except KeyError as exc:
        raise RuntimeError(f"missing loaded weight tensor {exc}")
    dense = mx.dequantize(packed, scales, biases, group_size=64, bits=8)
    if tuple(dense.shape) != (row["M"], row["K"]):
        raise RuntimeError(
            "weight shape mismatch: got={} expected={}".format(
                tuple(dense.shape), (row["M"], row["K"])
            )
        )
    x = mx.zeros(row["replay_A_shape"], dtype=mx.bfloat16)
    refs = [x, dense, packed, scales] + ([biases] if biases is not None else [])
    mx.eval(refs)
    allocations = {
        "input_bytes": bytes_for(row["replay_A_shape"]),
        "dense_weight_bytes": bytes_for((row["M"], row["K"])),
        "output_bytes": bytes_for(row["replay_output_shape"]),
        "packed_source_bytes_estimate": int(packed.size) * 4,
        "scales_bytes_estimate": bytes_for(scales.shape),
        "biases_bytes_estimate": bytes_for(biases.shape) if biases is not None else 0,
    }
    if arm in {"quantized_q4", "quantized_q4_default"}:
        q4, scales4, biases4 = mx.quantize(dense, group_size=64, bits=4)
        refs = [x, q4, scales4] + ([biases4] if biases4 is not None else [])
        mx.eval(refs)
        allocations["quantized_weight_bytes_estimate"] = int(q4.size) * 4
        allocations["quantized_scales_bytes_estimate"] = bytes_for(scales4.shape)
        allocations["quantized_biases_bytes_estimate"] = (
            bytes_for(biases4.shape) if biases4 is not None else 0
        )
        del dense
    else:
        dense_t = mx.transpose(dense)
        mx.eval([dense_t])
    allocations["total_bytes"] = sum(allocations.values())
    weight_file_bytes = sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )
    memory_after_alloc = memory()
    B(
        "R27-ENV",
        "class_index=%d position=%d arm=%s M=%d N=%d K=%d launches_per_rep=%d launches_per_layer=%.6f shape_digest=%s wheel_so_md5=%s model=%s resolved_model=%s weight_name=%s source_bits=8 target_bits=%s weight_file_bytes=%d allocation_bytes=%d active_after_load_bytes=%d pin_env=%s"  # noqa: UP031
        % (
            class_index,
            position,
            arm,
            row["M"],
            row["N"],
            row["K"],
            row["launches_per_rep"],
            row["launches_per_layer"],
            shape["shape_list_digest_sha256"],
            wheel_md5,
            model_src,
            model_dir,
            prefix,
            4 if arm in {"quantized_q4", "quantized_q4_default"} else "dense_bf16",
            weight_file_bytes,
            allocations["total_bytes"],
            memory_after_load["active_bytes"],
            os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        ),
    )
    B(
        "R27-MEMORY",
        "class_index=%d arm=%s active_after_alloc_bytes=%d peak_after_alloc_bytes=%d cache_after_alloc_bytes=%d"  # noqa: UP031
        % (
            class_index,
            arm,
            memory_after_alloc["active_bytes"],
            memory_after_alloc["peak_bytes"],
            memory_after_alloc["cache_bytes"],
        ),
    )
    records = []
    for rep in range(10):
        t0 = time.perf_counter()
        outputs = []
        for _launch in range(row["launches_per_rep"]):
            if arm == "dense_ref":
                launched = mx.matmul(x, dense_t)
            else:
                launched = mx.quantized_matmul(
                    x,
                    q4,
                    scales4,
                    biases4,
                    transpose=True,
                    group_size=64,
                    bits=4,
                )
            outputs.append(launched)
        mx.eval(outputs)
        live_with_outputs = mx.get_active_memory()
        wall_ms = (time.perf_counter() - t0) * 1000
        del outputs
        live_after_free = mx.get_active_memory()
        peak_after_free = mx.get_peak_memory()
        cache_after_free = mx.get_cache_memory()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "wall_ms": wall_ms,
            "matmul_launches": row["launches_per_rep"],
            "live_with_outputs_bytes": live_with_outputs,
            "live_after_free_bytes": live_after_free,
            "peak_after_free_bytes": peak_after_free,
            "cache_after_free_bytes": cache_after_free,
        }
        records.append(record)
        B(
            "R27-REP-END",
            "class_index=%d arm=%s rep=%d wall_ms=%.6f matmul_launches=%d live_with_outputs_bytes=%d live_after_free_bytes=%d peak_after_free_bytes=%d cache_after_free_bytes=%d"  # noqa: UP031
            % (
                class_index,
                arm,
                rep,
                wall_ms,
                row["launches_per_rep"],
                live_with_outputs,
                live_after_free,
                peak_after_free,
                cache_after_free,
            ),
        )
    walls = [r["wall_ms"] for r in records if not r["cold"]]
    steady = {
        "n": len(walls),
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "walls_ms": walls,
    }
    valid = len(records) == 10 and len(walls) == 9
    payload = {
        "class_index": class_index,
        "smoke_position": position,
        "mode": "timed",
        "arm": arm,
        "shape": row,
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "wheel_so_md5": wheel_md5,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "weight_name": prefix,
        "weight_source": "loaded q8full model dequantized to bf16",
        "target_quantization": (
            "affine 4-bit group_size=64"
            if arm in {"quantized_q4", "quantized_q4_default"}
            else "dense bf16"
        ),
        "allocation_bytes": allocations,
        "weight_file_bytes": weight_file_bytes,
        "memory_after_load": memory_after_load,
        "memory_after_alloc": memory_after_alloc,
        "pin_env": os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        "reps": records,
        "steady": steady,
        "valid": valid,
    }
    output_path(out, class_index, arm).write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "R27-DONE",
        "class_index=%d arm=%s run_rc=%d valid=%s median_ms=%s spread_ms=%s allocation_bytes=%d"  # noqa: UP031
        % (
            class_index,
            arm,
            0 if valid else 2,
            valid,
            steady["median_ms"],
            steady["spread_ms"],
            allocations["total_bytes"],
        ),
    )
    return 0 if valid else 2


if __name__ == "__main__":
    arm = sys.argv[3] if len(sys.argv) > 3 else "unknown"
    out_dir = sys.argv[4] if len(sys.argv) > 4 else "."
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R27-ERROR",
            "class={} arm={} {}: {}".format(
                CURRENT_CLASS,
                arm,
                type(exc).__name__,
                str(exc).replace("\n", " ")[:500],
            ),
        )
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        output_path(Path(out_dir), CURRENT_CLASS, arm).write_text(
            json.dumps(
                {
                    "class_index": CURRENT_CLASS,
                    "arm": arm,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
