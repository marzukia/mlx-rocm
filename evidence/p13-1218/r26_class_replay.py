#!/usr/bin/env python3
"""ROUND 26: one deduplicated GEMM class per process."""

import hashlib
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import mlx.core as mx

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
LAYER_COUNT = 32
CURRENT_CLASS = "unknown"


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


def output_path(out, class_index, mode):
    label = os.environ.get("R26_RUN_LABEL", "")
    suffix = "_" + label if label else ""
    return out / (f"class_{class_index}_{mode}{suffix}.json")


def main():
    global CURRENT_CLASS
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: r26_class_replay.py SHAPE_JSON SMOKE_POSITION MODE OUT_DIR"
        )
    shape_path, position_text, mode, out_dir = sys.argv[1:]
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
    allocations = {
        "a_bytes": bytes_for(row["replay_A_shape"]),
        "b_bytes": bytes_for(row["replay_B_shape"]),
        "output_bytes": bytes_for(row["replay_output_shape"]),
    }
    alloc_mode = os.environ.get("R26_ALLOC_MODE", "zeros")
    if alloc_mode == "dequant_owner":
        allocations["dequant_source_bytes"] = bytes_for(row["replay_B_shape"])
        allocations["quantized_source_bytes_estimate"] = allocations[
            "dequant_source_bytes"
        ]
    allocations["total_bytes"] = sum(allocations.values())
    B(
        "R26C-ENV",
        "class_index=%d smoke_position=%d mode=%s M=%d N=%d K=%d dt=%d batch=%d path=%s algo=%s launches_per_rep=%d launches_per_layer=%.6f shape_digest=%s wheel_so_md5=%s allocation_bytes=%d allocation_mode=%s pin_env=%s"  # noqa: UP031
        % (
            class_index,
            position,
            mode,
            row["M"],
            row["N"],
            row["K"],
            row["dt"],
            row["batch"],
            row["path"],
            row["algo"],
            row["launches_per_rep"],
            row["launches_per_layer"],
            shape["shape_list_digest_sha256"],
            wheel_md5,
            allocations["total_bytes"],
            alloc_mode,
            os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        ),
    )
    a = mx.zeros(row["replay_A_shape"], dtype=mx.bfloat16)
    if alloc_mode == "dequant_owner":
        source = mx.zeros(row["replay_B_shape"], dtype=mx.bfloat16)
        q, scales, biases = mx.quantize(source, group_size=64, bits=8)
        refs = [source, q, scales] + ([biases] if biases is not None else [])
        mx.eval([a] + refs)
        b = mx.dequantize(q, scales, biases, group_size=64, bits=8).astype(mx.bfloat16)
    elif alloc_mode == "zeros":
        b = mx.zeros(row["replay_B_shape"], dtype=mx.bfloat16)
    else:
        raise RuntimeError(f"unsupported allocation mode {alloc_mode}")
    mx.eval([a, b])
    work = [(a, b)] * row["launches_per_rep"]
    release_per_launch = os.environ.get("R26_RELEASE_PER_LAUNCH") == "1"
    launch_limit = int(os.environ.get("R26_LAUNCH_LIMIT", "0"))
    if launch_limit > 0:
        work = work[:launch_limit]
    memory_after_alloc = {
        "active_bytes": mx.get_active_memory(),
        "peak_bytes": mx.get_peak_memory(),
        "cache_bytes": mx.get_cache_memory(),
    }
    B(
        "R26C-MEMORY",
        "class_index=%d mode=%s alloc_mode=%s release_per_launch=%d launch_limit=%d active_after_alloc_bytes=%d peak_after_alloc_bytes=%d cache_after_alloc_bytes=%d"  # noqa: UP031
        % (
            class_index,
            mode,
            alloc_mode,
            release_per_launch,
            launch_limit,
            memory_after_alloc["active_bytes"],
            memory_after_alloc["peak_bytes"],
            memory_after_alloc["cache_bytes"],
        ),
    )
    smoke_reps = int(os.environ.get("R26_SMOKE_REPS", "2"))
    smoke_warmup = int(os.environ.get("R26_SMOKE_WARMUP", "1"))
    rep_count = smoke_reps if mode == "smoke" else 10
    records = []
    for rep in range(rep_count):
        B("R26C-REP-START", "class_index=%d rep=%d" % (class_index, rep))  # noqa: UP031
        t0 = time.perf_counter()
        if release_per_launch:
            for x, y in work:
                launched = mx.matmul(x, y)
                mx.eval([launched])
                del launched
            outputs = []
        else:
            outputs = [mx.matmul(x, y) for x, y in work]
            mx.eval(outputs)
        live_with_outputs = mx.get_active_memory()
        wall_ms = (time.perf_counter() - t0) * 1000
        del outputs
        live_after_free = mx.get_active_memory()
        peak_after_free = mx.get_peak_memory()
        cache_after_free = mx.get_cache_memory()
        records.append(
            {
                "rep": rep,
                "cold": rep == 0 and not (mode == "smoke" and smoke_warmup == 0),
                "wall_ms": wall_ms,
                "matmul_launches": len(work),
                "live_with_outputs_bytes": live_with_outputs,
                "live_after_free_bytes": live_after_free,
                "peak_after_free_bytes": peak_after_free,
                "cache_after_free_bytes": cache_after_free,
            }
        )
        B(
            "R26C-REP-END",
            "class_index=%d rep=%d wall_ms=%.6f matmul_launches=%d live_with_outputs_bytes=%d live_after_free_bytes=%d peak_after_free_bytes=%d cache_after_free_bytes=%d"  # noqa: UP031
            % (
                class_index,
                rep,
                wall_ms,
                len(work),
                live_with_outputs,
                live_after_free,
                peak_after_free,
                cache_after_free,
            ),
        )
    measured = (
        records[smoke_warmup:]
        if mode == "smoke"
        else [r for r in records if not r["cold"]]
    )
    walls = [r["wall_ms"] for r in measured]
    steady = {
        "n": len(walls),
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "walls_ms": walls,
    }
    valid = len(records) == rep_count and len(walls) == (1 if mode == "smoke" else 9)
    payload = {
        "class_index": class_index,
        "smoke_position": position,
        "mode": mode,
        "shape": row,
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "wheel_so_md5": wheel_md5,
        "allocation_mode": alloc_mode,
        "release_per_launch": release_per_launch,
        "launch_limit": launch_limit,
        "pin_env": os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        "allocation_bytes": allocations,
        "memory_after_alloc": memory_after_alloc,
        "reps": records,
        "steady": steady,
        "valid": valid,
        "parameter_count_definition": shape.get("parameter_count_definition", ""),
    }
    output_path(out, class_index, mode).write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "R26C-DONE",
        "class_index=%d mode=%s run_rc=%d valid=%s median_ms=%s spread_ms=%s allocation_bytes=%d"  # noqa: UP031
        % (
            class_index,
            mode,
            0 if valid else 2,
            valid,
            steady["median_ms"],
            steady["spread_ms"],
            allocations["total_bytes"],
        ),
    )
    return 0 if valid else 2


if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) > 3 else "unknown"
    out_dir = sys.argv[4] if len(sys.argv) > 4 else "."
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R26C-ERROR",
            "class={} mode={} {}: {}".format(
                CURRENT_CLASS,
                mode,
                type(exc).__name__,
                str(exc).replace("\n", " ")[:500],
            ),
        )
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        output_path(Path(out_dir), CURRENT_CLASS, mode).write_text(
            json.dumps(
                {
                    "class_index": CURRENT_CLASS,
                    "mode": mode,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
