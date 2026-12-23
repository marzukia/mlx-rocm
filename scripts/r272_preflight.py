#!/usr/bin/env python3
"""R272 untimed loaded-kernel correctness pre-flight."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx

EXPECTED_DIGEST = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"
EXPECTED_SO_MD5 = "2c9dfd4e5611b5defd39e3d745d4c95d"


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r272_preflight.py MODEL_SRC OUT_DIR")
    model_src, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ["R272_REPO"]).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5(so_path)
    if wheel_md5 != os.environ.get("R272_EXPECTED_SO_MD5", EXPECTED_SO_MD5):
        raise RuntimeError(f"installed library digest mismatch: {wheel_md5}")
    mx.set_default_device(mx.gpu)
    model, tok, _model_dir = R.load_engine(model_src)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError(f"prompt length mismatch: {len(ids)}")
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    print(
        "R272-PREFLIGHT-ENV "
        + json.dumps(
            {
                "repo_head": head,
                "library": str(so_path),
                "library_md5": wheel_md5,
                "device": str(mx.default_device()),
                "prompt_tokens": len(ids),
                "prompt_sha256": hashlib.sha256(
                    (" ".join(map(str, ids))).encode()
                ).hexdigest(),
                "release_knob": os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE"),
                "r159": os.environ.get("MLX_ROCM_R159"),
                "m128": os.environ.get("MLX_ROCM_ATTENTION_M128"),
                "untimed_repetitions": 1,
                "measured_repetitions": 0,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    tokens = R.identity_run(model, tok, ids, 8)
    digest = hashlib.sha256((" ".join(map(str, tokens))).encode()).hexdigest()
    payload = {
        "repo_head": head,
        "library": str(so_path),
        "library_md5": wheel_md5,
        "device": str(mx.default_device()),
        "prompt_tokens": len(ids),
        "prompt_sha256": hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest(),
        "generated_token_ids": tokens,
        "eight_token_digest": digest,
        "expected_digest": EXPECTED_DIGEST,
        "identity_status": "PASS" if digest == EXPECTED_DIGEST else "FAIL",
        "untimed_repetitions": 1,
        "measured_repetitions": 0,
        "wall_ms": None,
    }
    (out_dir / "preflight.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print("R272-PREFLIGHT " + json.dumps(payload, sort_keys=True), flush=True)
    return 0 if digest == EXPECTED_DIGEST else 2


if __name__ == "__main__":
    sys.exit(main())
