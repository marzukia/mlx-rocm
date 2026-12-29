#!/usr/bin/env python3
"""Run the RULING-4454 R305 attempt 2 reference-engine generation request."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

EXPECTED_TOKENS = 996
EXPECTED_PROMPT_SHA256 = (
    "13dfa6fb98fc7b0ad82f75144496ffe35a486887e3dec82fd2cf6f1b28857d3f"
)
GENERATED_TOKENS = 512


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
    ids = R.encode(tokenizer, text, chat=False)
    if len(ids) != EXPECTED_TOKENS:
        raise RuntimeError(
            f"chat=False prompt length is {len(ids)}, expected {EXPECTED_TOKENS}"
        )
    prompt_sha = hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest()
    if prompt_sha != EXPECTED_PROMPT_SHA256:
        raise RuntimeError(
            f"chat=False prompt digest is {prompt_sha}, expected {EXPECTED_PROMPT_SHA256}"
        )
    prompt_record = {
        "chat_form": "chat=False",
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "prompt_digest16": prompt_sha[:16],
        "prompt_ids": ids,
    }
    (out / "prompt-ids.json").write_text(
        json.dumps(prompt_record, indent=2, sort_keys=True) + "\n"
    )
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
        ["git", "-C", os.environ["R296_LLAMA_REPO"], "rev-parse", "HEAD"], text=True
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
            **prompt_record,
        }
        (out / "prompt.json").write_text(
            json.dumps(dry, indent=2, sort_keys=True) + "\n"
        )
        print(
            "R305-ATTEMPT2-DRY-DONE "
            + json.dumps(
                {
                    "status": "DRY",
                    "chat_form": "chat=False",
                    "prompt_tokens": len(ids),
                    "prompt_sha256": prompt_sha,
                    "prompt_digest16": prompt_sha[:16],
                    "model_file_md5": model_md5,
                    "source_model_file_md5": source_model_md5,
                    "server_md5": server_md5,
                    "build_id": build_id,
                    "n_predict": GENERATED_TOKENS,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    body = json.dumps(
        {
            "prompt": ids,
            "max_tokens": GENERATED_TOKENS,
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
    processed_prompt_tokens = int(timings.get("prompt_n", -1))
    tokens_evaluated = int(payload.get("tokens_evaluated", -1))
    if (
        processed_prompt_tokens != EXPECTED_TOKENS
        or tokens_evaluated != EXPECTED_TOKENS
    ):
        raise RuntimeError(
            f"reference processed prompt counts are prompt_n={processed_prompt_tokens}, tokens_evaluated={tokens_evaluated}, expected {EXPECTED_TOKENS}"
        )
    tokens = payload.get("tokens") or []
    if len(tokens) != GENERATED_TOKENS:
        raise RuntimeError(
            f"reference generated {len(tokens)} tokens, expected {GENERATED_TOKENS}"
        )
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
        **prompt_record,
        "processed_prompt_tokens": processed_prompt_tokens,
        "tokens_evaluated": tokens_evaluated,
        "n_predict": GENERATED_TOKENS,
        "generated_token_ids": tokens,
        "generated_prefix": content[:240],
        "generated_text": content,
        "request": {
            "max_tokens": GENERATED_TOKENS,
            "n_predict": GENERATED_TOKENS,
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
        "R305-ATTEMPT2-CLIENT-DONE "
        + json.dumps(
            {
                "status": "COMPLETE",
                "chat_form": "chat=False",
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha,
                "prompt_digest16": prompt_sha[:16],
                "processed_prompt_tokens": processed_prompt_tokens,
                "tokens_evaluated": tokens_evaluated,
                "n_predict": GENERATED_TOKENS,
                "generated_count": len(tokens),
                "first8": tokens[:8],
                "decoded_prefix": content[:240],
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
