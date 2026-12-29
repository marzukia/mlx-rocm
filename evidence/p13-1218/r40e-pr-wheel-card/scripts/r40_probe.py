#!/usr/bin/env python3
"""R40 one-process, three-rep prefill probe with FA_PROFILE absent."""

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

mx = None
np = None
R = None

if "FA_PROFILE" in os.environ:
    raise RuntimeError("FA_PROFILE must be absent for every R40 wall arm")
if "R28_PHASE" in os.environ:
    raise RuntimeError("R28_PHASE must be absent")

REPO = Path(os.environ["R40_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def _so_base():
    for line in Path("/proc/self/maps").read_text().splitlines():
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


def _symbol_address(wheel_so, needle):
    output = subprocess.check_output(["nm", "-C", str(wheel_so)], text=True)
    for line in output.splitlines():
        match = re.match(r"^([0-9a-fA-F]+)\s+[A-Za-z]\s+(.*)$", line)
        if match and needle in match.group(2):
            return int(match.group(1), 16)
    return None


def cache_snapshot(wheel_so):
    base = _so_base()
    counters_symbol = _symbol_address(wheel_so, "dequant_cache_counters()::c")
    peak_symbol = _symbol_address(wheel_so, "alloc_active_cache_peak")
    if counters_symbol is None or peak_symbol is None:
        return None
    fields = {
        "hits": 0,
        "inserts": 24,
        "lru_evictions": 48,
        "cache_bytes_peak": 88,
    }
    result = {
        name: ctypes.c_uint64.from_address(base + counters_symbol + offset).value
        for name, offset in fields.items()
    }
    result["active_cache_peak"] = ctypes.c_uint64.from_address(base + peak_symbol).value
    result["state"] = (
        "churned"
        if result["lru_evictions"] > 0 or result["active_cache_peak"] > 6272581632
        else "churn-free"
    )
    return result


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r40_probe.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    global mx, np, R
    print(f"R40-ARM-ENV-GATE venv={os.environ.get('R40_VENV', 'UNKNOWN')}", flush=True)
    try:
        import mlx.core as mx_module
        import numpy as np_module
    except Exception as exc:
        print(f"R40-ARM-ENV-GATE FAIL error={type(exc).__name__}: {exc}", flush=True)
        raise
    np = np_module
    mx = mx_module
    import run as R_module

    R = R_module
    gate_wheel_so = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    gate_md5 = md5_file(gate_wheel_so)
    try:
        mlx_version = mx.__version__
    except AttributeError:
        try:
            from importlib.metadata import version as package_version

            mlx_version = package_version("mlx")
        except Exception:  # noqa: BLE001
            mlx_version = "UNKNOWN"
    print(
        f"R40-ARM-ENV-GATE numpy_import=PASS mlx_core_import=PASS mlx_version={mlx_version} libmlx_so_md5={gate_md5}",
        flush=True,
    )
    expected_md5 = os.environ["R40_EXPECTED_SO_MD5"]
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
    arm = os.environ.get("R40_ARM", "unknown")
    print(
        "R40-ENV "
        + json.dumps(
            {
                "arm": arm,
                "wheel_md5": actual_md5,
                "repo_head": repo_head,
                "resolved_model": str(model_dir),
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha,
                "fa_profile": "absent",
                "decode": "FROZEN_NO_DECODE_ARM",
                "warmup_reps": 2,
                "measured_reps": 3,
                "shape": "GRADED_IN_MODEL_CAUSAL",
            },
            sort_keys=True,
        ),
        flush=True,
    )

    for warmup in range(2):
        R.identity_run(model, tok, ids, 1)

    walls = []
    cache_records = []
    tokens_1 = None
    for rep in range(3):
        started = time.perf_counter()
        tokens_1 = R.identity_run(model, tok, ids, 1)
        wall_ms = (time.perf_counter() - started) * 1000
        walls.append(wall_ms)
        mx.eval(mx.array(tokens_1, dtype=mx.int32))
        cache = cache_snapshot(wheel_so)
        cache_records.append(cache)
        if cache is None:
            print(f"R40-CACHE-UNAVAILABLE arm={arm} rep={rep}", flush=True)
        else:
            print(
                "R40-CACHE "
                + json.dumps({"arm": arm, "rep": rep, **cache}, sort_keys=True),
                flush=True,
            )
        print(
            f"R40-REP arm={arm} rep={rep} wall_ms={wall_ms:.9f} stream_sha={stream_sha(tokens_1)}",
            flush=True,
        )

    tokens_8 = R.identity_run(model, tok, ids, 8)
    os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
    logits = model(mx.array([ids], dtype=mx.int32))
    last = logits[:, -1, :]
    mx.eval(last)
    last_array = np.array(last)
    digest = hashlib.sha256(last_array.tobytes()).hexdigest()
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    np.save(out / "last-logits.npy", last_array)
    top10 = [int(value) for value in np.argsort(last_array.reshape(-1))[-10:][::-1]]
    record = {
        "arm": arm,
        "wheel_md5": actual_md5,
        "repo_head": repo_head,
        "resolved_model": str(model_dir),
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "fa_profile": "absent",
        "decode": "FROZEN_NO_DECODE_ARM",
        "wall_ms": walls,
        "cache": cache_records,
        "generated_token_ids_1": tokens_1,
        "stream_sha_1": stream_sha(tokens_1),
        "generated_token_ids_8": tokens_8,
        "stream_sha_8": stream_sha(tokens_8),
        "logits_sha256": digest,
        "logits_top10": top10,
        "logits_shape": list(last_array.shape),
        "expected": {
            "stream_1": EXPECTED_STREAM_1,
            "stream_8": EXPECTED_STREAM_8,
            "logits": EXPECTED_LOGITS,
        },
    }
    (out / "result.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R40-PROBE-DONE "
        + json.dumps(
            {
                "arm": arm,
                "wheel_md5": actual_md5,
                "stream_1_pass": record["stream_sha_1"] == EXPECTED_STREAM_1,
                "stream_8_pass": record["stream_sha_8"] == EXPECTED_STREAM_8,
                "logits_sha256": digest,
            },
            sort_keys=True,
        ),
        flush=True,
    )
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
        print(f"R40-PROBE-ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
