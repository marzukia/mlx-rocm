#!/usr/bin/env python3
"""R454 Gate 6b: one single-arm, board-window run."""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

EXPECTED_SO_MD5 = os.environ.get("R70_EXPECTED_SO_MD5", "")
N_REPS = int(os.environ.get("R70_REPS", "2"))
GEN_TOKENS = int(os.environ.get("R70_GEN_TOKENS", "512"))
ARMS = ("hybrid", "full-packed", "full-off")
FACES = {
    "phi4-mini": {
        "prompt_tokens": 978,
        "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
        "model": "Phi-4-mini",
        "banked_stream_sha": "3cb65cad26f0a517",
    },
    "gemma-4-e4b": {"prompt_tokens": 982, "model": "Gemma 4 E4B it"},
}


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_sha(ids):
    return hashlib.sha256(" ".join(str(i) for i in ids).encode()).hexdigest()[:16]


def prompt_sha(ids):
    return hashlib.sha256(" ".join(str(i) for i in ids).encode()).hexdigest()


def direct_generation(model, ids, n, arm):
    from mlx_lm.generate import make_prompt_cache

    cache = make_prompt_cache(model, max_kv_size=None)
    initial = "0" if arm in ("full-off", "hybrid") else "1"
    final = "1" if arm in ("full-packed", "hybrid") else "0"
    os.environ["MLX_ROCM_PACKED_WORD_OUTPUT"] = initial
    started = time.perf_counter()
    logits = model(mx.array([ids]), cache=cache)
    mx.eval(logits)
    prefill_ms = (time.perf_counter() - started) * 1000
    current = int(mx.argmax(logits[0, -1]))
    stream = [current]
    if arm == "hybrid":
        os.environ["MLX_ROCM_PACKED_WORD_OUTPUT"] = "1"
        print("R454_G6CR_LEG_SWITCH prefill_packed=0 decode_packed=1", flush=True)
    started = time.perf_counter()
    for _ in range(n - 1):
        logits = model(mx.array([[current]]), cache=cache)
        mx.eval(logits)
        current = int(mx.argmax(mx.squeeze(logits)))
        stream.append(current)
    decode_ms = (time.perf_counter() - started) * 1000
    return stream, prefill_ms, decode_ms, initial, final


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in FACES or sys.argv[4] not in ARMS:
        raise SystemExit("usage: r454_g6b_probe.py FACE MODEL_SRC OUT_DIR ARM")
    if not EXPECTED_SO_MD5:
        raise RuntimeError("R70_EXPECTED_SO_MD5 is required")
    if N_REPS < 2 or GEN_TOKENS < 2:
        raise RuntimeError("R70_REPS >= 2 and R70_GEN_TOKENS >= 2 required")
    face, model_src, out_dir, arm = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ.get("R70_REPO", str(Path.cwd()))).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
    ):
        os.environ.pop(name, None)
    wheel = md5_file(repo / "python/mlx/lib/libmlx.so")
    if wheel != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel}")
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    harness = md5_file(repo / "harness/f32_logits.py")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tokenizer, model_dir = R.load_engine(model_src)
    ids = R.encode(
        tokenizer, (repo / "harness/battery/identity_prompt.txt").read_text(), chat=True
    )
    expected = FACES[face]
    if len(ids) != expected["prompt_tokens"]:
        raise RuntimeError(
            f"prompt length mismatch: {len(ids)} != {expected['prompt_tokens']}"
        )
    if "prompt_sha256" in expected and prompt_sha(ids) != expected["prompt_sha256"]:
        raise RuntimeError("prompt sha mismatch")
    anchors = json.loads(
        (repo / "harness/pins/llama-anchors-9070xt-1209.json").read_text()
    )["rows"]
    anchor = next(row for row in anchors if row["model"] == expected["model"])
    records = []
    for rep in range(N_REPS):
        record = {
            "rep": rep,
            "cold": rep == 0,
            "prompt_tokens": len(ids),
            "prompt_sha256": prompt_sha(ids),
        }
        try:
            stream, prefill_ms, decode_ms, prefill_packed, decode_packed = (
                direct_generation(model, ids, GEN_TOKENS, arm)
            )
            record.update(
                {
                    "generated_token_ids": stream,
                    "stream_sha": stream_sha(stream),
                    "prefill_wall_ms": prefill_ms,
                    "decode_wall_ms": decode_ms,
                    "full_wall_ms": prefill_ms + decode_ms,
                    "prefill_packed_word_output": prefill_packed,
                    "decode_packed_word_output": decode_packed,
                }
            )
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        records.append(record)
        print("R454_G6CR_REP " + json.dumps(record, sort_keys=True), flush=True)
        if "error" in record:
            break
    successful = [r for r in records if "error" not in r]
    steady = [r for r in successful if not r["cold"]]
    output_gate = {"status": "ERROR"}
    try:
        os.environ["MLX_ROCM_PACKED_WORD_OUTPUT"] = "0" if arm == "full-off" else "1"
        tokens = R.identity_run(model, tokenizer, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        array = np.array(last.astype(mx.float32))
        output_gate = {
            "generated_token_ids": tokens,
            "count": len(tokens),
            "stream_sha": stream_sha(tokens),
            "logits_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "last_logits_shape": list(last.shape),
            "logits_dtype": str(last.dtype),
            "logits_hash_dtype": "float32",
            "packed_word_output": os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT"),
        }
        print("R454_G6CR_OUTPUT " + json.dumps(output_gate, sort_keys=True), flush=True)
    except Exception as exc:  # noqa: BLE001
        output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        print("R454_G6CR_OUTPUT_ERROR " + output_gate["error"], flush=True)
    finally:
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)

    def median(key):
        return statistics.median([r[key] for r in steady]) if steady else None

    prefill = median("prefill_wall_ms")
    decode = median("decode_wall_ms")
    full = median("full_wall_ms")
    lane_rate = 1000 * (GEN_TOKENS - 1) / decode if decode else None
    matched_rate = 1000 * GEN_TOKENS / decode if decode else None
    full_rate = 1000 * GEN_TOKENS / full if full else None
    prompt_rate = 1000 * len(ids) / prefill if prefill else None
    stream_stable = (
        bool(successful) and len({r.get("stream_sha") for r in successful}) == 1
    )
    valid = (
        len(records) == N_REPS
        and not any("error" in r for r in records)
        and stream_stable
        and bool(steady)
        and output_gate.get("count") == 8
    )
    payload = {
        "face": face,
        "arm": arm,
        "run_id": os.environ.get("R454_G6CR_RUN_ID", "unknown"),
        "valid": valid,
        "complete": len(records) == N_REPS and not any("error" in r for r in records),
        "repo_head": head,
        "wheel_so_md5": wheel,
        "harness_md5": harness,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "binary_source": os.environ.get("R70_BINARY_SOURCE", "unknown"),
        "engine_change": os.environ.get("R70_ENGINE_CHANGE", "NONE"),
        "build_fingerprint": os.environ.get("R454_BUILD_FINGERPRINT", wheel),
        "packed_word_output": os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT"),
        "prefill_packed_word_output": "0" if arm in ("full-off", "hybrid") else "1",
        "decode_packed_word_output": "1" if arm in ("full-packed", "hybrid") else "0",
        "f32_logits": os.environ.get("MLX_ROCM_F32_LOGITS"),
        "last_pos_debug": os.environ.get("MLX_ROCM_LAST_POS_DEBUG"),
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "generation_tokens": GEN_TOKENS,
        "decode_tokens": GEN_TOKENS - 1,
        "reps": records,
        "steady": {
            "n": len(steady),
            "median_prefill_ms": prefill,
            "median_decode_ms": decode,
            "median_full_ms": full,
            "prefill_walls_ms": [r.get("prefill_wall_ms") for r in steady],
            "decode_walls_ms": [r.get("decode_wall_ms") for r in steady],
            "full_walls_ms": [r.get("full_wall_ms") for r in steady],
        },
        "prompt_tok_s": prompt_rate,
        "anchor_prompt_tok_s": anchor["prefill_tok_s"],
        "anchor_prompt_n": anchor["prompt_n"],
        "prompt_pct_of_anchor": (
            100 * prompt_rate / anchor["prefill_tok_s"] if prompt_rate else None
        ),
        "decode_tok_s_lane": lane_rate,
        "decode_tok_s_matched": matched_rate,
        "decode_tok_s_full_window": full_rate,
        "anchor_decode_tok_s": anchor["decode_tok_s"],
        "anchor_gen_n": anchor["gen_n"],
        "decode_pct_of_anchor_lane": (
            100 * lane_rate / anchor["decode_tok_s"] if lane_rate else None
        ),
        "decode_pct_of_anchor_matched": (
            100 * matched_rate / anchor["decode_tok_s"] if matched_rate else None
        ),
        "stream_stable": stream_stable,
        "stream_bank_match": bool(successful)
        and all(
            r.get("stream_sha") == expected.get("banked_stream_sha") for r in successful
        ),
        "output_gate": output_gate,
        "algorithm_blob": None,
        "algorithm_blob_status": "pending_log_finalize",
        "algorithm_observations": [],
        "batched_recipe": "rocblas_f32_solution_index_0",
        "rocblas_f32_solution_index": 0,
        "rocblas_f32_batched_solution_index": 0,
        "env_knobs": {
            name: os.environ.get(name)
            for name in (
                "MLX_ROCM_PACKED_WORD_OUTPUT",
                "MLX_ROCM_F32_LOGITS",
                "MLX_ROCM_LAST_POS_DEBUG",
                "MLX_ROCM_GEMM_F32_SOLUTION_INDEX",
                "MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX",
                "R70_REPO",
                "R70_EXPECTED_SO_MD5",
                "R70_BINARY_SOURCE",
                "R70_ENGINE_CHANGE",
            )
        },
    }
    (out / f"{face}-{arm}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"R454_G6CR_ARM_DONE face={face} arm={arm} valid={valid} stream_stable={stream_stable} output_stream={output_gate.get('stream_sha')} output_logits={output_gate.get('logits_sha256')}",
        flush=True,
    )
    return 0 if valid else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        face = sys.argv[1] if len(sys.argv) > 1 else "unknown"
        (out_dir / f"{face}-ERROR.json").write_text(
            json.dumps(
                {
                    "face": face,
                    "status": "ERROR",
                    "valid": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"R454_G6CR_ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
        )
        sys.exit(1)
