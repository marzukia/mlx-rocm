#!/usr/bin/env python3
"""ROUND 35B: one exact 420-token llama.cpp reference arm."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
N = 420


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r35b_probe.py MODEL_SRC OUT_DIR GGUF")
    model_src, out_dir, gguf = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cli = os.environ.get(
        "LLAMA_CLI", str(Path.home() / "llama.cpp/build-rocm/bin/llama-cli")
    )
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    tok = AutoTokenizer.from_pretrained(model_src)

    def encode(value):
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": value}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return tok.encode([rendered])[0]

    full_ids = encode(text)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978")
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(text[:mid])) <= N:
            lo = mid
        else:
            hi = mid - 1
    prompt = text[:lo]
    ids = encode(prompt)
    if len(ids) != N:
        raise RuntimeError("prefix did not produce exactly 420 tokens")
    prompt_path = out / "prompt_420.txt"
    prompt_path.write_text(prompt)
    print(
        "R35B-PREPARE N=%d prompt_n=%d prefix_chars=%d prompt_sha256=%s"  # noqa: UP031
        % (N, len(ids), len(prompt), hashlib.sha256(prompt.encode()).hexdigest()),
        flush=True,
    )
    command = [
        cli,
        "-m",
        gguf,
        "-f",
        str(prompt_path),
        "-n",
        "1",
        "--temp",
        "0",
        "-ngl",
        "99",
        "-t",
        "8",
        "-v",
        "--no-display-prompt",
    ]
    arm_log = out / "r35b_arm_420.log"
    start = time.monotonic()
    with arm_log.open("w") as stream:
        try:
            proc = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    wall_ms = (time.monotonic() - start) * 1000
    (out / "r35b_arm_420.rc").write_text(str(rc) + "\n")
    matches = re.findall(
        r"prompt eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens",
        arm_log.read_text(errors="replace"),
    )
    exact = [(float(wall), int(tokens)) for wall, tokens in matches if int(tokens) == N]
    if exact:
        measured_ms, processed = exact[-1]
        tok_s = processed / (measured_ms / 1000.0)
    else:
        measured_ms, processed, tok_s = None, None, None
    passed = rc == 0 and processed == N and measured_ms is not None
    result = {
        "status": "PASS" if passed else "FAIL",
        "arm": "420",
        "rc": rc,
        "prompt_n": processed,
        "requested_n": N,
        "wall_ms": measured_ms,
        "tok_s": tok_s,
        "process_wall_ms": wall_ms,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "gguf_md5": md5(gguf),
        "llama_cli_md5": md5(cli),
        "counters": "not_applicable_reference",
        "logits_sha256": "not_applicable_reference",
        "path_label": "REFERENCE",
        "timing_matches": matches,
    }
    (out / "r35b.json").write_text(json.dumps(result, indent=2) + "\n")
    print("R35B-ARM " + json.dumps(result, sort_keys=True), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
