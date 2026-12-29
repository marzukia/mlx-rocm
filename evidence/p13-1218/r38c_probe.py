#!/usr/bin/env python3
"""ROUND 38C: four N=420 reps in one cold or warm process."""

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))
sys.path.insert(0, str(REPO / "evidence/p13-1218"))

import mlx.core as mx
import numpy as np
import run as R
from mlx_lm.generate import generate_step
from r29a2_probe import (
    B,
    md5_file,
    prompt_sha,
    sha_stream,
    snapshot,
    so_path,
    weight_file_bytes,
)

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
N = 420
REPS = 4


def run_rep(model, tok, ids, mode, rep_index, discarded=False):
    captured_logits = {}
    capture_output = not discarded

    def capture_logits(_tokens, logits):
        if capture_output and "logits_sha256" not in captured_logits:
            array = np.array(logits)
            captured_logits["logits_sha256"] = hashlib.sha256(
                array.tobytes()
            ).hexdigest()
            captured_logits["last_logits_shape"] = list(array.shape)
        return logits

    before = snapshot()
    start_ns = time.monotonic_ns()
    error = None
    tokens = []
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile() as capture:
        os.dup2(capture.fileno(), 2)
        try:
            prompt = mx.array(list(ids), dtype=mx.int32)
            for token, _logprobs in generate_step(
                prompt,
                model,
                max_tokens=8 if capture_output else 1,
                logits_processors=[capture_logits] if capture_output else [],
            ):
                tokens.append(int(token))
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            capture.seek(0)
            captured = capture.read().decode(errors="replace")
    after = snapshot()
    path_counts = {}
    for line in captured.splitlines():
        if "[gemm-decide]" in line and "path=" in line:
            path = line.split("path=", 1)[1].split()[0]
            path_counts[path] = path_counts.get(path, 0) + 1
    record = {
        "arm": "%d-%s" % (N, mode),  # noqa: UP031
        "N": N,
        "mode": mode,
        "rep": rep_index,
        "discarded": discarded,
        "prompt_n": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "wall_ms": (time.monotonic_ns() - start_ns) / 1e6,
        "hits": after["hits"] - before["hits"],
        "inserts": after["inserts"] - before["inserts"],
        "evictions": after["evictions"] - before["evictions"],
        "decide_lines": captured.count("[gemm-decide]"),
        "path_counts": path_counts,
        "generated_token_ids": tokens,
        "token_count": len(tokens),
        "stream_sha": sha_stream(tokens),
        "logits_sha256": captured_logits.get("logits_sha256"),
        "last_logits_shape": captured_logits.get("last_logits_shape"),
        "error": error,
    }
    B(
        "R38C-REP" if not discarded else "R38C-WARMUP",
        json.dumps(record, sort_keys=True),
    )
    return record


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in {"cold", "warm"}:
        raise SystemExit("usage: r38c_probe.py cold|warm MODEL_SRC OUT_DIR")
    mode, model_src, out_dir = sys.argv[1:]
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
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("full 32-layer depth required")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978")
    ids = full_ids[:N]
    warmups = []
    if mode == "warm":
        for rep in range(3):
            warmups.append(run_rep(model, tok, ids, mode, rep, discarded=True))
    records = [run_rep(model, tok, ids, mode, rep) for rep in range(REPS)]
    complete = all(
        rec["error"] is None and rec["token_count"] == 8 and rec["logits_sha256"]
        for rec in records
    )
    payload = {
        "mode": mode,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weight_file_bytes(model_dir),
        "N": N,
        "prompt_sha256": prompt_sha(ids),
        "threshold_env": os.environ.get("MLX_ROCM_QMM_DEQUANT_M_THRESHOLD", "unset"),
        "wmma_env": os.environ.get("MLX_ROCM_WMMA_QMM", "unset"),
        "warmups": warmups,
        "reps": records,
        "complete": complete and len(records) == REPS,
    }
    (out / (mode + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
