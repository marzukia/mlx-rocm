#!/usr/bin/env python3
"""R35 unprofiled in-model FA_PROFILE probe with per-rep self-gates."""

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if os.environ.get("FA_PROFILE") != "1":
    raise RuntimeError("FA_PROFILE=1 is required")
if "R28_PHASE" in os.environ:
    raise RuntimeError("R28_PHASE must be absent")

REPO = Path(os.environ["R35_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_TOKENS_8 = [976, 88835, 540, 52186, 382, 261, 9800, 3675]


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def load_r23(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    for name in ("mlx_r23_reset", "mlx_r23_start", "mlx_r23_stop"):
        getattr(lib, name).argtypes = []
    lib.mlx_r23_dump.argtypes = [ctypes.c_char_p]
    lib.mlx_r23_dump.restype = None
    return lib


def read_dump(path):
    metadata = {}
    launch_stamps = 0
    eval_stamps = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith("R23_DUMP "):
            for item in line.split()[1:]:
                key, value = item.split("=", 1)
                metadata[key] = int(value)
        elif line.startswith("L "):
            launch_stamps += 1
        elif line.startswith("E "):
            eval_stamps += 1
    metadata["recorded_launch_stamps"] = launch_stamps
    metadata["recorded_eval_stamps"] = eval_stamps
    return metadata


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r35_probe.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R35_EXPECTED_SO_MD5"]
    wheel_so = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    actual_md5 = md5_file(wheel_so)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {actual_md5} != {expected_md5}")
    lib = load_r23(wheel_so)
    lib.mlx_r23_reset()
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
    prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    print(
        "R35-ENV "
        + json.dumps(
            {
                "arm": "unprofiled_in_model_fa_profile",
                "wheel_md5": actual_md5,
                "repo_head": repo_head,
                "resolved_model": str(model_dir),
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha,
                "fa_profile": os.environ["FA_PROFILE"],
                "r28_phase": "absent",
                "rocprofv3": "absent",
                "tmpdir": os.environ.get("TMPDIR"),
                "warmup_reps": 2,
                "measured_reps": 3,
                "m_chunks": 1,
                "rows_per_launch": 128,
                "expected_fused_launches": 31,
                "expected_decode_path_launches": 64,
                "expected_logsumexp_launches": 2,
                "shape": "GRADED_IN_MODEL_CAUSAL",
            },
            sort_keys=True,
        ),
        flush=True,
    )

    def one_token_call():
        started = time.perf_counter()
        tokens = R.identity_run(model, tok, ids, 1)
        return tokens, (time.perf_counter() - started) * 1000

    for warmup in range(2):
        tokens, wall = one_token_call()
        print(
            f"R35-WARMUP rep={warmup} wall_ms={wall:.9f} stream_sha={stream_sha(tokens)}",
            flush=True,
        )

    for rep in range(3):
        rep_dir = out / f"rep-{rep}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        dump_path = rep_dir / "r23.dump"
        print(f"R35-REP-START rep={rep}", flush=True)
        lib.mlx_r23_start()
        start_ns = time.perf_counter_ns()
        started = time.perf_counter()
        tokens_1 = R.identity_run(model, tok, ids, 1)
        wall_ms = (time.perf_counter() - started) * 1000
        end_ns = time.perf_counter_ns()
        lib.mlx_r23_stop()
        mx.eval(mx.array(tokens_1, dtype=mx.int32))
        lib.mlx_r23_dump(str(dump_path).encode())
        r23 = read_dump(dump_path)
        print(
            f"R35-REP-END rep={rep} wall_ms={wall_ms:.9f} stream_sha={stream_sha(tokens_1)} r23_launch_count={r23.get('launch_count', 0)} r23_eval_count={r23.get('eval_count', 0)}",
            flush=True,
        )
        tokens_8 = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        digest = hashlib.sha256(np.array(last).tobytes()).hexdigest()
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
        gate = {
            "wall_pass": abs(wall_ms - 145.0205) <= 5.454,
            "stream_1_pass": stream_sha(tokens_1) == EXPECTED_STREAM_1,
            "stream_8_pass": stream_sha(tokens_8) == EXPECTED_STREAM_8
            and tokens_8 == EXPECTED_TOKENS_8,
            "logits_pass": digest == EXPECTED_LOGITS,
        }
        gate["pass"] = all(gate.values())
        record = {
            "rep": rep,
            "wall_ms": wall_ms,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "generated_token_ids_1": tokens_1,
            "stream_sha_1": stream_sha(tokens_1),
            "generated_token_ids_8": tokens_8,
            "stream_sha_8": stream_sha(tokens_8),
            "logits_sha256": digest,
            "r23": r23,
            "gate": gate,
            "wheel_md5": actual_md5,
            "repo_head": repo_head,
            "prompt_tokens": len(ids),
            "prompt_sha256": prompt_sha,
            "m_chunks": 1,
            "rows_per_launch": 128,
            "shape": "GRADED_IN_MODEL_CAUSAL",
        }
        (rep_dir / "result.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R35-REP-GATE " + json.dumps({"rep": rep, **gate}, sort_keys=True),
            flush=True,
        )
        if not gate["pass"]:
            return 2
    print("R35-PROBE-DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "error-result.json").write_text(
            json.dumps(
                {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, indent=2
            )
            + "\n"
        )
        print(f"R35-PROBE-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
