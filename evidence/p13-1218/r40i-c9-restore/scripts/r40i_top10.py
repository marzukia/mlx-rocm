#!/usr/bin/env python3
"""Capture full logits and top-10 order for one R40i cell."""

import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def main():
    if len(sys.argv) != 7:
        raise SystemExit("usage: r40i_top10.py LABEL REPO TARGET MODEL PROMPT OUT")
    label, repo_name, target_name, model_name, _prompt_name, out_name = sys.argv[1:]
    repo = Path(repo_name).resolve()
    target = Path(target_name).resolve()
    out = Path(out_name)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(model_name)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    prompt_override = os.environ.get("R140_PROMPT_JSON") or os.environ.get(
        "R141_PROMPT_JSON"
    )
    if prompt_override:
        prompt_payload = json.loads(Path(prompt_override).read_text())
        ids = prompt_payload["ids"]
        if len(ids) != prompt_payload["prompt_tokens"]:
            raise RuntimeError("prompt override count mismatch")
    tokens = R.identity_run(model, tok, ids, 8)
    os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
    logits = model(mx.array([ids], dtype=mx.int32))
    last = logits[:, -1, :]
    mx.eval(last)
    array = np.array(last)
    flat = array[0]
    top = np.argsort(flat)[-10:][::-1]
    np.save(out / f"{label}-logits.npy", array)
    payload = {
        "label": label,
        "repo_head": __import__("subprocess")
        .check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
        .strip(),
        "wheel_md5": md5(target / "mlx/lib/libmlx.so"),
        "model": str(model_dir),
        "prompt_tokens": len(ids),
        "generated_token_ids": tokens,
        "stream_sha": stream_sha(tokens),
        "logits_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "last_logits_shape": list(array.shape),
        "top10_indices": [int(value) for value in top],
        "top10_values": [float(flat[value]) for value in top],
        "mlx_rocm_vars": {
            key: value
            for key, value in os.environ.items()
            if key.startswith("MLX_ROCM_")
        },
    }
    (out / f"{label}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print("R40I-TOP10 " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
