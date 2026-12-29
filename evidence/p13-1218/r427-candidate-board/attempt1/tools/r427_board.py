#!/usr/bin/env python3
"""R309 merged-wheel reading-leg face: cold rep plus ten steady reps."""

import ctypes
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(os.environ.get("RB_REPO", str(Path(__file__).resolve().parents[2])))
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import numpy as np
import run as R

EXPECTED_SO_MD5 = os.environ.get(
    "R309_EXPECTED_SO_MD5", "30e465268d539206082cfb8a48d07702"
)
EXPECTED_GENERATE_MD5 = "4ad7ae0aa223e98f799cccc0f0149a0f"
EXPECTED_CACHE_MD5 = "b42ec192015b9ec61f8645eed49922f7"
N_REPS = int(os.environ.get("R309_REPS", "11"))
SOURCE_HEAD = os.environ.get("R309_SOURCE_HEAD", "unknown")
RECORD_HEAD = os.environ.get("R309_RECORD_HEAD", "unknown")
MLX_VERSION = mx.__version__
CONTINUE_ON_ERROR = os.environ.get("RB_CONTINUE_ON_ERROR") == "1"
CHURN_STATE_LABEL = os.environ.get("RB_CHURN_STATE_LABEL") == "1"
COUNTER_OFFSETS = {
    "hits": 0x7D769F8,
    "inserts": 0x7D76A10,
    "evictions": 0x7D76A28,
    "cache_peak": 0x7D76A50,
    "cap": 0x7D76A58,
    "effective_cap": 0x7D76B98,
}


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


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


BASE = so_base()


class CounterLayout(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_long),
        ("weak_drops", ctypes.c_long),
        ("weak_drop_bytes", ctypes.c_long),
        ("inserts", ctypes.c_long),
        ("insert_bytes", ctypes.c_long),
        ("reinserts", ctypes.c_long),
        ("lru_evictions", ctypes.c_long),
        ("lru_evict_bytes", ctypes.c_long),
        ("evict_freed_calls", ctypes.c_long),
        ("evict_freed_entries", ctypes.c_long),
        ("evict_freed_bytes", ctypes.c_long),
        ("cache_bytes_peak", ctypes.c_long),
        ("max_bytes_effective", ctypes.c_size_t),
        ("resident_entries", ctypes.c_long),
        ("resident_bytes", ctypes.c_long),
        ("residency_headroom_target", ctypes.c_long),
        ("scratch_pool_bytes", ctypes.c_size_t),
        ("scratch_uses", ctypes.c_long),
        ("scratch_bytes_peak", ctypes.c_long),
    ]


def load_counter_offsets():
    library = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    output = subprocess.check_output(["nm", "-C", str(library)], text=True)
    counter_base = None
    effective_cap = None
    for line in output.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        try:
            address = int(parts[0], 16)
        except ValueError:
            continue
        if "dequant_cache_counters()::c" in parts[2]:
            counter_base = address
        if "dequant_cache_effective_cap()::c" in parts[2]:
            effective_cap = address
    if counter_base is None or effective_cap is None:
        raise RuntimeError("required counter symbols missing")
    return {
        "hits": counter_base + CounterLayout.hits.offset,
        "inserts": counter_base + CounterLayout.inserts.offset,
        "evictions": counter_base + CounterLayout.lru_evictions.offset,
        "cache_peak": counter_base + CounterLayout.cache_bytes_peak.offset,
        "cap": counter_base + CounterLayout.max_bytes_effective.offset,
        "effective_cap": effective_cap,
    }


COUNTER_OFFSETS = load_counter_offsets()


def snapshot():
    return {
        name: ctypes.c_uint64.from_address(BASE + offset).value
        for name, offset in COUNTER_OFFSETS.items()
    }


def weight_file_bytes(model_dir):
    return sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: reading_board.py FACE MODEL_SRC OUT_DIR")
    face, model_src, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    B("RB-FACE-START", f"face={face}")
    model, tok, model_dir = R.load_engine(model_src)
    so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(so_path)
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    lm_generate = importlib.import_module("mlx_lm.generate")
    lm_cache = importlib.import_module("mlx_lm.models.cache")

    generate_path = Path(lm_generate.__file__).resolve()
    cache_path = Path(lm_cache.__file__).resolve()
    generate_md5 = md5_file(generate_path)
    cache_md5 = md5_file(cache_path)
    if generate_md5 != EXPECTED_GENERATE_MD5:
        raise RuntimeError(f"generate.py md5 mismatch: {generate_md5}")
    if cache_md5 != EXPECTED_CACHE_MD5:
        raise RuntimeError(f"models/cache.py md5 mismatch: {cache_md5}")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    prompt_sha256 = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    weights = weight_file_bytes(model_dir)
    active_loaded = mx.get_active_memory()
    B(
        "RB-ENV",
        "face=%s model=%s resolved_model=%s wheel_so_md5=%s generate_py=%s generate_py_md5=%s cache_py=%s cache_py_md5=%s release=0 gen_tokens=0 prompt_tokens=%d prompt_sha256=%s reps=%d cold_excluded=1 weight_file_bytes=%d active_loaded_bytes=%d counter_layout=symbol-loader"  # noqa: UP031
        % (
            face,
            model_src,
            model_dir,
            wheel_md5,
            generate_path,
            generate_md5,
            cache_path,
            cache_md5,
            len(ids),
            prompt_sha256,
            N_REPS,
            weights,
            active_loaded,
        ),
    )
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        cache_before = mx.get_cache_memory()
        t0 = time.perf_counter()
        try:
            tokens = R.identity_run(model, tok, ids, 0)
        except Exception as exc:  # noqa: BLE001
            wall_ms = (time.perf_counter() - t0) * 1000
            after = snapshot()
            cache_after = mx.get_cache_memory()
            record = {
                "rep": rep,
                "cold": rep == 0,
                "wall_ms": wall_ms,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "evictions": after["evictions"] - before["evictions"],
                "cache_memory_before_bytes": cache_before,
                "cache_memory_after_bytes": cache_after,
            }
            records.append(record)
            B(
                "RB-REP-DIED",
                "face=%s rep=%d wall_ms=%.3f evictions=%d error=%s"  # noqa: UP031
                % (face, rep, wall_ms, record["evictions"], record["error"]),
            )
            if CONTINUE_ON_ERROR:
                continue
            break
        wall_ms = (time.perf_counter() - t0) * 1000
        after = snapshot()
        active_after = mx.get_active_memory()
        cache_after = mx.get_cache_memory()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "wall_ms": wall_ms,
            "hits": after["hits"] - before["hits"],
            "inserts": after["inserts"] - before["inserts"],
            "evictions": after["evictions"] - before["evictions"],
            "cache_peak": after["cache_peak"],
            "cap": after["cap"],
            "effective_cap": after["effective_cap"],
            "active_before_bytes": active_before,
            "active_after_bytes": active_after,
            "cache_memory_before_bytes": cache_before,
            "cache_memory_after_bytes": cache_after,
            "stream_sha": sha_stream(tokens),
        }
        records.append(record)
        B(
            "RB-REP",
            "face=%s rep=%d cold=%s wall_ms=%.3f hits=%d inserts=%d evictions=%d cache_peak=%d cap=%d effective_cap=%d active_before_bytes=%d active_after_bytes=%d cache_memory_before_bytes=%d cache_memory_after_bytes=%d stream_sha=%s"  # noqa: UP031
            % (
                face,
                rep,
                rep == 0,
                wall_ms,
                record["hits"],
                record["inserts"],
                record["evictions"],
                record["cache_peak"],
                record["cap"],
                record["effective_cap"],
                active_before,
                active_after,
                cache_before,
                cache_after,
                record["stream_sha"],
            ),
        )
    output_gate = {}
    output_gate_valid = True
    if face == "phi4-mini" and os.environ.get("R427_OUTPUT_GATE") == "1":
        tokens = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        arr = np.array(last)
        output_gate = {
            "generated_token_ids": tokens,
            "count": len(tokens),
            "stream_sha": sha_stream(tokens),
            "logits_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "last_logits_shape": list(last.shape),
        }
        output_gate_valid = (
            output_gate["logits_sha256"]
            == "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
            and output_gate["stream_sha"].startswith("adc48af7")
        )
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
        B("RB-OUTPUT", str(output_gate))
    steady = [r for r in records if not r["cold"] and "error" not in r]
    walls = [r["wall_ms"] for r in steady]
    evictions = [r.get("evictions", 0) for r in records]
    successful = [r for r in records if "error" not in r]
    stream_stable = (
        bool(successful) and len({r.get("stream_sha") for r in successful}) == 1
    )
    # Zero cap counters are valid for models that do not use the dequant cache.
    counter_layout_valid = bool(successful) and all(
        all(
            key in r
            for key in (
                "hits",
                "inserts",
                "evictions",
                "cache_peak",
                "cap",
                "effective_cap",
            )
        )
        for r in successful
    )
    churned = any(evictions)
    complete = len(records) == N_REPS
    valid = (
        complete
        and stream_stable
        and counter_layout_valid
        and (not churned or CHURN_STATE_LABEL)
        and output_gate_valid
    )
    steady_result = {
        "n": len(walls),
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "walls_ms": walls,
    }
    payload = {
        "face": face,
        "source_head": SOURCE_HEAD,
        "record_head": RECORD_HEAD,
        "mlx_version": MLX_VERSION,
        "counter_offsets": COUNTER_OFFSETS,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "generate_py": str(generate_path),
        "generate_py_md5": generate_md5,
        "cache_py": str(cache_path),
        "cache_py_md5": cache_md5,
        "release_knob": "0",
        "gen_tokens": 0,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha256,
        "weight_file_bytes": weights,
        "active_loaded_bytes": active_loaded,
        "reps": records,
        "steady": steady_result,
        "evictions": evictions,
        "churned": churned,
        "churn_state_label": CHURN_STATE_LABEL,
        "n_reps": N_REPS,
        "stream_stable": stream_stable,
        "output_gate": output_gate,
        "counter_layout_valid": counter_layout_valid,
        "complete": complete,
        "valid": valid,
    }
    (out / (face + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "RB-STEADY",
        "face=%s n=%d median_ms=%s spread_ms=%s evictions=%s stream_stable=%s valid=%s"  # noqa: UP031
        % (
            face,
            len(walls),
            "{:.3f}".format(steady_result["median_ms"]) if walls else "missing",
            "{:.3f}".format(steady_result["spread_ms"]) if walls else "missing",
            evictions,
            stream_stable,
            valid,
        ),
    )
    B("RB-FACE-DONE", "face=%s run_rc=%d valid=%s" % (face, 0 if valid else 2, valid))  # noqa: UP031
    return 0 if valid else 2


if __name__ == "__main__":
    face = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "RB-ERROR",
            "face={} {}: {}".format(
                face, type(exc).__name__, str(exc).replace("\n", " ")[:500]
            ),
        )
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / (face + ".json")).write_text(
            json.dumps(
                {
                    "face": face,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
