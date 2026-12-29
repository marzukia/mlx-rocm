#!/usr/bin/env python3
"""R34 three-rep FA_PROFILE phase-mix probe."""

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
    raise RuntimeError("R28_PHASE must be absent")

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
        raise SystemExit("usage: r34_faphase_probe.py MODEL_SRC OUT_DIR")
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
    prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    repo_head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    kernel_source_md5 = md5_file(REPO / "mlx/backend/rocm/flash_attention_wmma.hip")
    print(
        "R34-ENV "
        + json.dumps(
            {
                "arm": "fa_profile_phase_mix",
                "wheel_md5": actual_md5,
                "kernel_source_md5": kernel_source_md5,
                "repo_head": repo_head,
                "resolved_model": str(model_dir),
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha,
                "fa_profile": os.environ["FA_PROFILE"],
                "r28_phase": "absent",
                "tmpdir": os.environ.get("TMPDIR"),
                "warmup_reps": 2,
                "measured_reps": 3,
                "probe_call_launches": 1,
                "in_model_graded_pass_launches": 31,
                "causal_mask": "absent",
                "shape": "NON_CAUSAL_SHAPE",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    attention = model.layers[0].self_attn
    heads, kv_heads, head_dim = (
        attention.n_heads,
        attention.n_kv_heads,
        attention.head_dim,
    )
    print(f"R34-ATTN-DIMS H={heads} Hk={kv_heads} D={head_dim}", flush=True)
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

    for _ in range(2):
        attn_wall()
    walls = []
    records = []
    for rep in range(3):
        start_ns = time.perf_counter_ns()
        wall = attn_wall()
        end_ns = time.perf_counter_ns()
        walls.append(wall)
        records.append(
            {"rep": rep, "start_ns": start_ns, "end_ns": end_ns, "wall_ms": wall}
        )
        print(
            f"R34-REP rep={rep} wall_ms={wall:.9f} start_ns={start_ns} end_ns={end_ns}",
            flush=True,
        )
    ordered = sorted(walls)
    payload = {
        "status": "R34_PHASE_MIX_PROBE_DONE",
        "arm": "fa_profile_phase_mix",
        "wheel_md5": actual_md5,
        "kernel_source_md5": kernel_source_md5,
        "repo_head": repo_head,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "warmup_reps": 2,
        "measured_reps": 3,
        "walls_ms": walls,
        "records": records,
        "probe_call_launches": 1,
        "in_model_graded_pass_launches": 31,
        "causal_mask": "absent",
        "shape": "NON_CAUSAL_SHAPE",
        "median_ms": ordered[1],
        "sampling": "aggregate across workgroups; cycles are not wall; block-0-only print",
    }
    (out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(f"R34-ATTN-WALL median={ordered[1]:.4f} ms", flush=True)
    print("R34-PROBE-DONE", flush=True)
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
        print(f"R34-PROBE-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
