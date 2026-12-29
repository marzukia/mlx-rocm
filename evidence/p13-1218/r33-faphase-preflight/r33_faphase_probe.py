#!/usr/bin/env python3
"""R33 FA_PROFILE phase-mix probe; the launcher controls whether it runs."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("FA_PROFILE") != "1":
    raise RuntimeError("FA_PROFILE=1 is required")
if "R28_PHASE" in os.environ:
    raise RuntimeError("R28_PHASE must be absent for the FA_PROFILE arm")

REPO = Path(os.environ["R33_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r33_faphase_probe.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R33_EXPECTED_SO_MD5"]
    wheel_so = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    actual_md5 = md5_file(wheel_so)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {actual_md5} != {expected_md5}")
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    model, tok, model_dir = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError(f"prompt length mismatch: {len(ids)}")
    repo_head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    print(
        "R33-ENV "
        + json.dumps(
            {
                "arm": "fa_profile_phase_mix",
                "wheel_md5": actual_md5,
                "repo_head": repo_head,
                "resolved_model": str(model_dir),
                "prompt_tokens": len(ids),
                "prompt_sha256": hashlib.sha256(
                    " ".join(map(str, ids)).encode()
                ).hexdigest(),
                "fa_profile": os.environ["FA_PROFILE"],
                "r28_phase": "absent",
                "protocol": "8_warm_8_probe_med3",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    layer0 = model.layers[0]
    attention = layer0.self_attn
    heads, kv_heads, head_dim = (
        attention.n_heads,
        attention.n_kv_heads,
        attention.head_dim,
    )
    print(f"R33-ATTN-DIMS H={heads} Hk={kv_heads} D={head_dim}", flush=True)
    q = mx.random.normal((1, heads, len(ids), head_dim), dtype=mx.bfloat16)
    k = mx.random.normal((1, kv_heads, len(ids), head_dim), dtype=mx.bfloat16)
    v = mx.random.normal((1, kv_heads, len(ids), head_dim), dtype=mx.bfloat16)
    mx.eval(q, k, v)

    def attn_wall():
        started = time.perf_counter()
        result = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / (head_dim**0.5)
        )
        mx.eval(result)
        return (time.perf_counter() - started) * 1000

    for _ in range(8):
        attn_wall()
    probe_walls = [attn_wall() for _ in range(8)]
    med3_walls = sorted(attn_wall() for _ in range(3))
    payload = {
        "status": "R33_PHASE_MIX_PROBE_DONE",
        "arm": "fa_profile_phase_mix",
        "wheel_md5": actual_md5,
        "repo_head": repo_head,
        "prompt_tokens": len(ids),
        "prompt_sha256": hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest(),
        "probe_walls_ms": probe_walls,
        "med3_walls_ms": med3_walls,
        "med3_ms": med3_walls[1],
        "sampling": "block-0-only FAPHASE; cycles are not wall",
    }
    (out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(f"R33-ATTN-WALL med3={med3_walls[1]:.4f} ms", flush=True)
    print("R33-PROBE-DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps(
                {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, indent=2
            )
            + "\n"
        )
        print(f"R33-PROBE-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
