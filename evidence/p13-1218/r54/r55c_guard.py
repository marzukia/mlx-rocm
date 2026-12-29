#!/usr/bin/env python3
"""R55c CPU-only llama31 float16/BF16 side-by-side round guard."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def significand_bits(value):
    if value == 0:
        return 0
    numerator, _ = abs(float(value)).as_integer_ratio()
    while numerator % 2 == 0:
        numerator //= 2
    return numerator.bit_length()


def hex_third_digit(value):
    mantissa = value.split("p", 1)[0].split(".", 1)
    digits = mantissa[1] if len(mantissa) == 2 else ""
    return digits[2] if len(digits) >= 3 else "0"


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r55c_guard.py MODEL_SRC OUT_DIR REPO")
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
    totals = {
        "float16": {
            "changed_elements": 0,
            "max_abs_change": 0.0,
            "max_relative_change": 0.0,
        },
        "bfloat16": {
            "changed_elements": 0,
            "max_abs_change": 0.0,
            "max_relative_change": 0.0,
        },
    }
    total_elements = 0
    samples = []
    chunk_size = 8192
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
        original = np.array(chunk)
        rounded = {
            "float16": np.array(chunk.astype(mx.float16).astype(mx.float64)),
            "bfloat16": np.array(chunk.astype(mx.bfloat16).astype(mx.float64)),
        }
        total_elements += int(original.size)
        for label, values in rounded.items():
            difference = np.abs(original - values)
            changed = original != values
            totals[label]["changed_elements"] += int(np.count_nonzero(changed))
            if difference.size:
                totals[label]["max_abs_change"] = max(
                    totals[label]["max_abs_change"], float(difference.max())
                )
                relative = difference / np.maximum(np.abs(original), 1e-30)
                totals[label]["max_relative_change"] = max(
                    totals[label]["max_relative_change"], float(relative.max())
                )
        if len(samples) < 8:
            for index in np.argwhere(original != 0)[: 8 - len(samples)]:
                row, col = int(index[0]), int(index[1])
                value = float(original[row, col])
                f16_value = float(rounded["float16"][row, col])
                bf16_value = float(rounded["bfloat16"][row, col])
                samples.append(
                    {
                        "row": start + row,
                        "col": col,
                        "f64": value,
                        "f64_hex": value.hex(),
                        "float16_roundtrip_f64": f16_value,
                        "float16_roundtrip_hex": f16_value.hex(),
                        "bfloat16_roundtrip_f64": bf16_value,
                        "bfloat16_roundtrip_hex": bf16_value.hex(),
                        "float16_exact": value == f16_value,
                        "bfloat16_exact": value == bf16_value,
                        "f64_significand_bits": significand_bits(value),
                        "float16_significand_bits": significand_bits(f16_value),
                        "bfloat16_significand_bits": significand_bits(bf16_value),
                        "f64_third_hex_digit": hex_third_digit(value.hex()),
                    }
                )
        mx.clear_cache()
        print(f"R55C-PROGRESS rows={end}/{weight.shape[0]}", flush=True)
    if len(samples) != 8:
        raise RuntimeError(f"expected eight samples, got {len(samples)}")
    for label in totals:  # noqa: PLC0206
        totals[label]["total_elements"] = total_elements
        totals[label]["changed_fraction"] = (
            totals[label]["changed_elements"] / total_elements
            if total_elements
            else None
        )
        totals[label]["relative_formula"] = "abs(f64-roundtrip)/max(abs(f64),1e-30)"
    census = {
        "sample_count": len(samples),
        "float16_exact_samples": sum(sample["float16_exact"] for sample in samples),
        "bfloat16_exact_samples": sum(sample["bfloat16_exact"] for sample in samples),
        "f64_significand_bits": [sample["f64_significand_bits"] for sample in samples],
        "float16_significand_bits": [
            sample["float16_significand_bits"] for sample in samples
        ],
        "bfloat16_significand_bits": [
            sample["bfloat16_significand_bits"] for sample in samples
        ],
        "f64_third_hex_digits": [sample["f64_third_hex_digit"] for sample in samples],
        "significand_bits_definition": "bit length of the odd numerator after reducing abs(value).as_integer_ratio()",
    }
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
        "float16_round": totals["float16"],
        "bfloat16_round": totals["bfloat16"],
        "samples": samples,
        "mantissa_bit_census": census,
        "cloudy_ruling": {
            "r54b_comparison": "CONFOUNDED_BF16_COARSER_THAN_F16",
            "engine_wide_instrument_property": "HOLDS",
            "arithmetic_path_scope": "HOLDS",
            "phi4_checkpoint_provenance_branch": "DOES_NOT_FIRE",
            "scope_before_r55c": "MEASURED_ON_SAMPLES_BY_CLOUDY_NOT_MEASURED_ON_COUNTS",
        },
        "scope": {
            "engine_change": "NONE",
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("R55C-RESULT " + json.dumps(result, sort_keys=True), flush=True)
    print("R55C-DONE", flush=True)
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
        print(f"R55C-ERROR {type(exc).__name__}: {str(exc)[:500]}", flush=True)
        sys.exit(1)
