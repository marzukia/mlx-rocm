#!/usr/bin/env python3
"""ROUND 26: replay the banked steady GEMM multiset without per-call sync."""

import hashlib
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import mlx.core as mx

N_REPS = 10
LAYER_COUNT = 32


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
    if getattr(mx, "__file__", None):
        return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    return Path(mx.__path__[0]) / "lib" / "libmlx.so"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r26_replay.py SHAPE_JSON OUT_DIR")
    shape_path, out_dir = map(Path, sys.argv[1:])
    shape = json.loads(shape_path.read_text())
    canonical = json.dumps(
        shape["classes"], sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != shape["shape_list_digest_sha256"]:
        raise RuntimeError("shape-list digest mismatch")
    if shape["layer_count"] != LAYER_COUNT or shape["launches_per_rep"] != 125:
        raise RuntimeError("unexpected shape-list layer count or launch total")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    wheel_md5 = md5_file(so_path())
    B(
        "R26-ENV",
        "shape_digest=%s wheel_so_md5=%s layers=%d reps=%d dtype=bfloat16 sync_policy=one_mx_eval_per_rep no_per_call_sync=true"  # noqa: UP031
        % (shape["shape_list_digest_sha256"], wheel_md5, LAYER_COUNT, N_REPS),
    )
    inputs = []
    for row in shape["classes"]:
        a = mx.zeros(row["replay_A_shape"], dtype=mx.bfloat16)
        b = mx.zeros(row["replay_B_shape"], dtype=mx.bfloat16)
        inputs.append((row, a, b))
    mx.eval([x for _row, a, b in inputs for x in (a, b)])
    work = []
    for row, a, b in inputs:
        for _ in range(row["launches_per_rep"]):
            work.append((row, a, b))
    if len(work) != 125:
        raise RuntimeError("expanded replay does not contain 125 matmuls")
    records = []
    for rep in range(N_REPS):
        B("R26-REP-START", "rep=%d" % rep)  # noqa: UP031
        t0 = time.perf_counter()
        outputs = [mx.matmul(a, b) for _row, a, b in work]
        mx.eval(outputs)
        wall_ms = (time.perf_counter() - t0) * 1000
        per_layer_ms = wall_ms / LAYER_COUNT
        records.append(
            {
                "rep": rep,
                "cold": rep == 0,
                "full_list_wall_ms": wall_ms,
                "per_layer_wall_ms": per_layer_ms,
                "matmul_launches": len(work),
            }
        )
        B(
            "R26-REP-END",
            "rep=%d full_list_wall_ms=%.6f per_layer_wall_ms=%.6f matmul_launches=%d"  # noqa: UP031
            % (rep, wall_ms, per_layer_ms, len(work)),
        )
        del outputs
    steady = [r for r in records if not r["cold"]]
    full_walls = [r["full_list_wall_ms"] for r in steady]
    layer_walls = [r["per_layer_wall_ms"] for r in steady]
    B(
        "R26-STEADY",
        "n=%d median_full_list_ms=%.6f spread_full_list_ms=%.6f median_per_layer_ms=%.6f spread_per_layer_ms=%.6f"  # noqa: UP031
        % (
            len(steady),
            statistics.median(full_walls),
            max(full_walls) - min(full_walls),
            statistics.median(layer_walls),
            max(layer_walls) - min(layer_walls),
        ),
    )
    payload = {
        "shape_list_digest_sha256": shape["shape_list_digest_sha256"],
        "shape_list": shape,
        "wheel_so_md5": wheel_md5,
        "layer_count": LAYER_COUNT,
        "reps": records,
        "steady": {
            "n": len(steady),
            "median_full_list_ms": statistics.median(full_walls),
            "spread_full_list_ms": max(full_walls) - min(full_walls),
            "median_per_layer_ms": statistics.median(layer_walls),
            "spread_per_layer_ms": max(layer_walls) - min(layer_walls),
            "full_list_walls_ms": full_walls,
            "per_layer_walls_ms": layer_walls,
        },
        "parameter_count_definition": shape["parameter_count_definition"],
    }
    (out / "replay.json").write_text(json.dumps(payload, indent=2) + "\n")
    B("R26-DONE", "run_rc=0")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        B(
            "R26-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        sys.exit(1)
