#!/usr/bin/env python3
"""Run the R296 leg-2 reference-engine generation request."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r296_client.py MODEL_SRC SERVER_URL OUT_DIR")
    model_src, server_url, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ["R296_REPO"]).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R
    from transformers import AutoTokenizer

    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    tokenizer = AutoTokenizer.from_pretrained(model_src)
    ids = R.encode(tokenizer, text, chat=True)
    if len(ids) != 1005:
        raise RuntimeError(f"reference prompt length is {len(ids)}, expected 1005")
    prompt_sha = hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest()
    model_file = Path(os.environ["R296_MODEL_FILE"])
    source_model_file = Path(
        os.environ.get(
            "R296_SOURCE_MODEL_FILE", str(Path(model_src) / "model.safetensors")
        )
    )
    server = Path(os.environ["R296_SERVER"])
    model_md5 = md5_file(model_file)
    source_model_md5 = md5_file(source_model_file)
    server_md5 = md5_file(server)
    build_id = subprocess.check_output(
        ["git", "-C", os.environ["R296_LLAMA_REPO"], "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if os.environ.get("R296_DRY") == "1":
        dry = {
            "status": "DRY",
            "model_src": model_src,
            "model_file": str(model_file),
            "model_file_md5": model_md5,
            "source_model_file": str(source_model_file),
            "source_model_file_md5": source_model_md5,
            "format_conversion": "GGUF Q4_K_M reference representation of the same source weights",
            "server": str(server),
            "server_md5": server_md5,
            "build_id": build_id,
            "prompt_tokens": len(ids),
            "prompt_sha256": prompt_sha,
            "prompt_ids": ids,
        }
        (out / "prompt.json").write_text(
            json.dumps(dry, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R296-DRY-DONE "
            + json.dumps(
                {
                    "status": "DRY",
                    "prompt_tokens": len(ids),
                    "prompt_sha256": prompt_sha,
                    "model_file_md5": model_md5,
                    "source_model_file_md5": source_model_md5,
                    "server_md5": server_md5,
                    "build_id": build_id,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    body = json.dumps(
        {
            "prompt": ids,
            "max_tokens": 32,
            "stream": False,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
            "return_tokens": True,
        }
    ).encode()
    with urllib.request.urlopen(
        server_url + "/completions", data=body, timeout=120
    ) as response:
        payload = json.loads(response.read())
    timings = payload.get("timings", {})
    if int(timings.get("prompt_n", -1)) != 1005:
        raise RuntimeError(f"reference prompt_n is {timings.get('prompt_n')}")
    tokens = payload.get("tokens") or []
    if len(tokens) != 32:
        raise RuntimeError(f"reference generated {len(tokens)} tokens, expected 32")
    content = payload.get("content")
    if content is None:
        content = tokenizer.decode(tokens, skip_special_tokens=False)
    result = {
        "status": "COMPLETE",
        "model_src": model_src,
        "model_file": str(model_file),
        "model_file_md5": model_md5,
        "source_model_file": str(source_model_file),
        "source_model_file_md5": source_model_md5,
        "format_conversion": "GGUF Q4_K_M reference representation of the same source weights",
        "server": str(server),
        "server_md5": server_md5,
        "build_id": build_id,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "generated_token_ids": tokens,
        "generated_text": content,
        "request": {
            "max_tokens": 32,
            "temperature": 0,
            "ignore_eos": True,
            "cache_prompt": False,
            "return_tokens": True,
        },
        "http_payload": payload,
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        "R296-CLIENT-DONE "
        + json.dumps(
            {
                "status": "COMPLETE",
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha,
                "generated_count": len(tokens),
                "first8": tokens[:8],
                "generated_text": content,
                "model_file_md5": model_md5,
                "server_md5": server_md5,
                "build_id": build_id,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
