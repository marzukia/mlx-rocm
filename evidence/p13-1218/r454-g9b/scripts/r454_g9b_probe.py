#!/usr/bin/env python3
"""Run one Gate 9 reference-side start and preserve its timing record."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

EXPECTED_RATE = 111.7
KILL_TOLERANCE = 0.02


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: r454_g9_probe.py START_INDEX CLI GGUF PROMPT_TEXT")
    index, cli, gguf, prompt_text = sys.argv[1:]
    if index not in ("1", "2", "3", "4", "5"):
        raise SystemExit("only timed starts 1 through 5 use this probe")
    out = Path(os.environ.get("R454_G9B_OUT", "/var/tmp/r454-g9b-output"))
    out.mkdir(parents=True, exist_ok=True)
    prompt = Path(prompt_text).read_text()
    command = [
        cli,
        "-m",
        gguf,
        "-p",
        prompt,
        "-n",
        "512",
        "--temp",
        "0",
        "-ngl",
        "99",
        "-t",
        "8",
        "-v",
    ]
    started = iso()
    start_ns = time.monotonic_ns()
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("R454_G9B_START_BOUND", "60")),
            check=False,
        )
        rc = result.returncode
        text = (result.stdout or "") + (result.stderr or "")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        text = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
    done = iso()
    log_path = out / f"start{index}.log"
    log_path.write_text(text)
    prompt_matches = re.findall(
        r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text
    )
    eval_matches = re.findall(
        r"(?<!prompt )eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text
    )
    prompt_ms, prompt_n = (
        (float(prompt_matches[-1][0]), int(prompt_matches[-1][1]))
        if prompt_matches
        else (None, None)
    )
    eval_ms, eval_n = (
        (float(eval_matches[-1][0]), int(eval_matches[-1][1]))
        if eval_matches
        else (None, None)
    )
    prompt_rate = prompt_n * 1000.0 / prompt_ms if prompt_ms else None
    eval_rate = eval_n * 1000.0 / eval_ms if eval_ms else None
    kill_met = bool(
        eval_rate is not None and abs(eval_rate / EXPECTED_RATE - 1.0) <= KILL_TOLERANCE
    )
    payload = {
        "start": int(index),
        "first_in_session": index == "1",
        "status": "COMPLETE" if rc == 0 and eval_rate is not None else "FAILED",
        "start_iso": started,
        "done_iso": done,
        "elapsed_s": (time.monotonic_ns() - start_ns) / 1e9,
        "returncode": rc,
        "command": command,
        "cli": cli,
        "gguf": gguf,
        "gguf_md5": md5(Path(gguf)),
        "gguf_size_bytes": Path(gguf).stat().st_size,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_text_path": prompt_text,
        "log": str(log_path),
        "prompt_ms": prompt_ms,
        "prompt_n": prompt_n,
        "prompt_tok_s": prompt_rate,
        "eval_ms": eval_ms,
        "eval_n": eval_n,
        "eval_tok_s": eval_rate,
        "expected_decode_tok_s": EXPECTED_RATE,
        "kill_tolerance": KILL_TOLERANCE,
        "kill_condition_met": kill_met,
        "verdict": "MATCH" if kill_met else "PROBE_NOT_MATCHED",
    }
    (out / f"start{index}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "start": int(index),
                "status": payload["status"],
                "eval_tok_s": eval_rate,
                "prompt_tok_s": prompt_rate,
                "kill_condition_met": kill_met,
            },
            sort_keys=True,
        )
    )
    return 0 if payload["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
