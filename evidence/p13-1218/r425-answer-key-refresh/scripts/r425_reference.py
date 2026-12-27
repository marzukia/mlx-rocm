#!/usr/bin/env python3
"""R425 frozen-vehicle reference generation on the graded chat-wrapped prompt."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_SERVER = "3c1f5c632b780f3ec521526ed8a96f6b"
EXPECTED_MODEL = "90e294d83e1846226b2507426510b689"
EXPECTED_SOURCE = "0e1b2b0242cddb14be611e390bedd89e"
EXPECTED_BUILD = "9ad28c31f576d14d681ab4880dea4d61ad112af1"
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
    if len(sys.argv) != 4:
        raise SystemExit("usage: r425_reference.py MODEL_SRC SERVER_URL OUT_DIR")
    model_src, server_url, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    gate = json.loads(Path(os.environ["R425_PROMPT_GATE"]).read_text())
    if gate.get("graded_form") != "chat-wrapped":
        raise RuntimeError("graded form is not chat-wrapped")
    prompt = gate["forms"]["chat-wrapped"]
    ids = prompt["prompt_ids"]
    if len(ids) != 1005 or prompt["prompt_sha256"] != EXPECTED_PROMPT:
        raise RuntimeError("graded prompt gate mismatch")
    model_file = Path(os.environ["R425_MODEL_FILE"])
    source_model = Path(os.environ["R425_SOURCE_MODEL_FILE"])
    server = Path(os.environ["R425_SERVER"])
    llama_repo = Path(os.environ["R425_LLAMA_REPO"])
    digests = {
        "server_md5": md5_file(server),
        "model_file_md5": md5_file(model_file),
        "source_model_file_md5": md5_file(source_model),
    }
    if digests != {
        "server_md5": EXPECTED_SERVER,
        "model_file_md5": EXPECTED_MODEL,
        "source_model_file_md5": EXPECTED_SOURCE,
    }:
        raise RuntimeError(f"frozen vehicle digest mismatch: {digests}")
    build_id = subprocess.check_output(
        ["git", "-C", str(llama_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if build_id != EXPECTED_BUILD:
        raise RuntimeError(f"reference build mismatch: {build_id}")
    started = datetime.now(timezone.utc).isoformat()
    body = json.dumps(
        {
            "prompt": ids,
            "max_tokens": 512,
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
    tokens = payload.get("tokens") or []
    if timings.get("prompt_n") != 1005 or payload.get("tokens_evaluated") != 1005:
        raise RuntimeError(f"reference prompt count mismatch: {timings}")
    if len(tokens) != 512:
        raise RuntimeError(f"reference generated {len(tokens)} tokens, expected 512")
    content = payload.get("content")
    if content is None:
        raise RuntimeError("reference response has no content")
    result = {
        "status": "COMPLETE",
        "session_start_utc": started,
        "session_done_utc": datetime.now(timezone.utc).isoformat(),
        "model_src": model_src,
        "model_file": str(model_file),
        "source_model_file": str(source_model),
        "server": str(server),
        "build_id": build_id,
        **digests,
        "prompt_form": "chat-wrapped",
        "prompt_tokens": len(ids),
        "prompt_sha256": EXPECTED_PROMPT,
        "job_form": "llama-server_completions_max_tokens_512",
        "timed_region": "scripts/r425_reference.py /completions timings.prompt_ms and timings.predicted_ms",
        "prefill_wall_ms": timings.get("prompt_ms"),
        "prefill_tok_s": timings.get("prompt_per_second"),
        "decode_wall_ms": timings.get("predicted_ms"),
        "decode_tok_s": timings.get("predicted_per_second"),
        "first8": tokens[:8],
        "generated_token_ids": tokens,
        "generated_count": len(tokens),
        "answer_ids_sha256": sha_tokens(tokens),
        "score_checksum": sha_tokens(tokens),
        "generated_text": content,
        "http_timings": timings,
    }
    (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "R425-REFERENCE-DONE "
        + json.dumps(
            {
                k: result[k]
                for k in (
                    "build_id",
                    "server_md5",
                    "model_file_md5",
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
