#!/usr/bin/env python3
"""R425 PR-build generation with matched prefill timing and a full answer."""

import hashlib
import importlib
import inspect
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_HEAD = "2614117e101a6b4689c145fd4ba2f52808802af5"
EXPECTED_SO = "30e465268d539206082cfb8a48d07702"
EXPECTED_GENERATE = "4ad7ae0aa223e98f799cccc0f0149a0f"
EXPECTED_CACHE = "b42ec192015b9ec61f8645eed49922f7"
EXPECTED_PROMPT = "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6"


def md5_file(path):
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_tokens(tokens):
    return hashlib.sha256((" ".join(map(str, tokens)).encode())).hexdigest()


def main():
    if len(sys.argv) != 4 or sys.argv[1] != "qwen35-4b":
        raise SystemExit("usage: r425_mlx.py qwen35-4b MODEL_SRC OUT_DIR")
    face, model_src, out_arg = sys.argv[1:]
    repo = Path(os.environ["R425_REPO"]).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import mlx.core as mx
    import run as R

    if (
        subprocess_head := __import__("subprocess")
        .check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
        .strip()
    ):
        if subprocess_head != EXPECTED_HEAD:
            raise RuntimeError(f"source head mismatch: {subprocess_head}")
    so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(so_path)
    if wheel_md5 != EXPECTED_SO:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    generate_path = Path(importlib.import_module("mlx_lm.generate").__file__).resolve()
    cache_path = Path(importlib.import_module("mlx_lm.models.cache").__file__).resolve()
    generate_md5 = md5_file(generate_path)
    cache_md5 = md5_file(cache_path)
    if generate_md5 != EXPECTED_GENERATE or cache_md5 != EXPECTED_CACHE:
        raise RuntimeError(f"dependency md5 mismatch: {generate_md5} {cache_md5}")
    model, tokenizer, model_dir = R.load_engine(model_src)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tokenizer, text, chat=True)
    if len(ids) != 1005 or sha_tokens(ids) != EXPECTED_PROMPT:
        raise RuntimeError(f"graded prompt mismatch: {len(ids)} {sha_tokens(ids)}")
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    reps = int(os.environ.get("R425_REPS", "11"))
    walls = []
    for rep in range(reps):
        t0 = time.perf_counter()
        R.identity_run(model, tokenizer, ids, 0)
        wall = (time.perf_counter() - t0) * 1000
        walls.append({"rep": rep, "cold": rep == 0, "wall_ms": wall})
    steady = [row["wall_ms"] for row in walls if not row["cold"]]
    prefill_ms = statistics.median(steady)
    t0 = time.perf_counter()
    tokens = R.identity_run(model, tokenizer, ids, 512)
    full_ms = (time.perf_counter() - t0) * 1000
    if len(tokens) != 512:
        raise RuntimeError(f"MLX generated {len(tokens)} tokens, expected 512")
    decode_ms = full_ms - prefill_ms
    if decode_ms <= 0:
        raise RuntimeError(f"non-positive decode wall: {decode_ms}")
    identity_line = inspect.getsourcelines(R.identity_run)[1]
    payload = {
        "status": "COMPLETE",
        "face": face,
        "session_start_utc": started,
        "session_done_utc": datetime.now(timezone.utc).isoformat(),
        "source_head": EXPECTED_HEAD,
        "wheel_so_md5": wheel_md5,
        "generate_py": str(generate_path),
        "generate_py_md5": generate_md5,
        "cache_py": str(cache_path),
        "cache_py_md5": cache_md5,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "prompt_form": "chat-wrapped",
        "prompt_tokens": len(ids),
        "prompt_sha256": EXPECTED_PROMPT,
        "job_form": "identity_run_gen_tokens_0_prefill_and_identity_run_gen_tokens_512_answer",
        "timed_region": f"harness/run.py:{identity_line} identity_run; scripts/r425_mlx.py prefill_loop_and_full_answer",
        "reps": walls,
        "prefill_wall_ms": prefill_ms,
        "full_wall_ms": full_ms,
        "decode_wall_ms": decode_ms,
        "decode_tok_s": 512 / (decode_ms / 1000),
        "decode_tok_s_gate2_basis": 511 / (decode_ms / 1000),
        "first8": tokens[:8],
        "generated_token_ids": tokens,
        "generated_count": len(tokens),
        "answer_ids_sha256": sha_tokens(tokens),
        "score_checksum": sha_tokens(tokens),
        "generated_text": tokenizer.decode(tokens, skip_special_tokens=False),
    }
    (out / "mlx.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "R425-MLX-DONE "
        + json.dumps(
            {
                k: payload[k]
                for k in (
                    "source_head",
                    "wheel_so_md5",
                    "prompt_form",
                    "prompt_tokens",
                    "prompt_sha256",
                    "prefill_wall_ms",
                    "decode_tok_s",
                    "first8",
                    "generated_count",
                    "score_checksum",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
