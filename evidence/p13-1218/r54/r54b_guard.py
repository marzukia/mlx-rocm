#!/usr/bin/env python3
"""R54b CPU-only llama31 dequantized-table BF16-round guard."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r54b_guard.py MODEL_SRC OUT_DIR REPO")
    model_src, out_dir, repo_arg = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(repo_arg).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    mx.set_default_device(mx.cpu)
    wheel_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(wheel_path)
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    _model, _tok, model_dir = R.load_engine(model_src)
    states = []
    import f32_logits

    states = [
        state
        for state in f32_logits._state.values()
        if state.get("ref") is not None and state["ref"]() is not None
    ]
    if len(states) != 1:
        raise RuntimeError(f"expected one f32-logits state, got {len(states)}")
    holder = states[0]["lm_holder"]
    states[0]["cache"].clear()
    f32_logits._state.clear()
    mx.clear_cache()
    weight = holder.weight
    scales = getattr(holder, "scales", None)
    biases = getattr(holder, "biases", None)
    group_size = getattr(holder, "group_size", 32)
    bits = getattr(holder, "bits", None)
    mode = getattr(holder, "mode", "affine")
    if weight.dtype != mx.uint32 or scales is None:
        raise RuntimeError(
            f"expected packed uint32 weights and scales, got {weight.dtype}"
        )
    chunk_size = 8192
    changed_elements = 0
    total_elements = 0
    max_abs_change = 0.0
    max_relative_change = 0.0
    changed_samples = []
    nonzero_samples = []
    for start in range(0, weight.shape[0], chunk_size):
        end = min(start + chunk_size, weight.shape[0])
        chunk = mx.dequantize(
            weight[start:end],
            scales[start:end],
            biases[start:end] if biases is not None else None,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float64,
        )
        mx.eval(chunk)
        original = __import__("numpy").array(chunk)
        rounded = __import__("numpy").array(
            chunk.astype(mx.bfloat16).astype(mx.float64)
        )
        difference = __import__("numpy").abs(original - rounded)
        changed = original != rounded
        changed_elements += int(__import__("numpy").count_nonzero(changed))
        total_elements += int(original.size)
        if difference.size:
            max_abs_change = max(max_abs_change, float(difference.max()))
            relative = difference / __import__("numpy").maximum(
                __import__("numpy").abs(original), 1e-30
            )
            max_relative_change = max(max_relative_change, float(relative.max()))
        for index in __import__("numpy").argwhere(changed)[:8]:
            row, col = int(index[0]), int(index[1])
            changed_samples.append(
                {
                    "row": start + row,
                    "col": col,
                    "f64": float(original[row, col]),
                    "bf16_roundtrip_f64": float(rounded[row, col]),
                    "f64_hex": float(original[row, col]).hex(),
                    "bf16_roundtrip_hex": float(rounded[row, col]).hex(),
                }
            )
        for index in __import__("numpy").argwhere(original != 0)[:8]:
            row, col = int(index[0]), int(index[1])
            nonzero_samples.append(
                {
                    "row": start + row,
                    "col": col,
                    "f64": float(original[row, col]),
                    "bf16_roundtrip_f64": float(rounded[row, col]),
                    "f64_hex": float(original[row, col]).hex(),
                    "bf16_roundtrip_hex": float(rounded[row, col]).hex(),
                }
            )
        mx.clear_cache()
        print(
            f"R54B-PROGRESS rows={end}/{weight.shape[0]} changed={changed_elements}",
            flush=True,
        )
    samples = (changed_samples if changed_samples else nonzero_samples)[:8]
    if changed_elements == 0:
        selected_read = "ROUNDING_IS_ENGINE_WIDE_INSTRUMENT_PROPERTY_AND_EVERY_F64_WITNESS_DENOMINATOR_IS_SCALE_DTYPE_ROUNDED"
    else:
        selected_read = "ZERO_IS_SPECIFIC_TO_8_BIT_BF16_COMBINATION_AND_PHI4_CHECKPOINT_PATH_IS_NAMED_PROVENANCE_ITEM"
    result = {
        "status": "COMPLETE",
        "device": "CPU_ONLY",
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "repo_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "wheel_so_md5": wheel_md5,
        "model_file_bytes": sum(
            path.stat().st_size
            for path in Path(model_dir).rglob("*.safetensors")
            if path.is_file()
        ),
        "weight": {
            "packed_dtype": str(weight.dtype),
            "scale_dtype": str(scales.dtype),
            "dequantized_dtype": str(chunk.dtype),
            "bits": bits,
            "group_size": group_size,
            "mode": mode,
            "table_shape": list(weight.shape),
        },
        "changed_elements": changed_elements,
        "total_elements": total_elements,
        "changed_fraction": (
            changed_elements / total_elements if total_elements else None
        ),
        "max_abs_change": max_abs_change,
        "max_relative_change": max_relative_change,
        "relative_formula": "abs(f64-bf16_roundtrip)/max(abs(f64),1e-30)",
        "samples": samples,
        "selected_read": selected_read,
        "scope": {
            "engine_change": "NONE",
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("R54B-RESULT " + json.dumps(result, sort_keys=True), flush=True)
    print("R54B-DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "error.json").write_text(
            json.dumps(
                {"status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:500]}"},
                indent=2,
            )
            + "\n"
        )
        print(f"R54B-ERROR {type(exc).__name__}: {str(exc)[:500]}", flush=True)
        sys.exit(1)
