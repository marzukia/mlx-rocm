#!/usr/bin/env python3
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

url = sys.argv[1].rstrip("/")
out = Path(sys.argv[2])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 10
prompt_path = Path(sys.argv[4])
prompt = json.loads(prompt_path.read_text())
ids = prompt["ids"]
expected_n = len(ids)
if expected_n != 1022:
    raise RuntimeError(f"reference prompt_n={expected_n}, expected 1022")
prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
records = []
for index in range(count):
    body = json.dumps(
        {
            "prompt": ids,
            "max_tokens": 1,
            "stream": False,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
        }
    ).encode()
    start = time.monotonic_ns()
    http_start = time.perf_counter()
    with urllib.request.urlopen(
        url + "/completions", data=body, timeout=30
    ) as response:
        payload = json.loads(response.read())
    http_wall_ms = (time.perf_counter() - http_start) * 1000
    end = time.monotonic_ns()
    timings = payload.get("timings", {})
    prompt_n = int(timings.get("prompt_n", -1))
    if prompt_n != expected_n:
        raise RuntimeError(f"reference prompt_n={prompt_n}, expected {expected_n}")
    record = {
        "index": index,
        "warmup": index == 0,
        "start_ns": start,
        "end_ns": end,
        "prompt_n": prompt_n,
        "prompt_ms": float(timings["prompt_ms"]),
        "http_wall_ms": http_wall_ms,
        "tokens_predicted": timings.get("tokens_predicted"),
    }
    records.append(record)
    print(
        f"R146_REF index={index} prompt_n={prompt_n} prompt_ms={record['prompt_ms']} http_wall_ms={http_wall_ms:.3f}"
    )
out.write_text(
    json.dumps(
        {
            "prompt_sha256": prompt_sha,
            "request_form": "prompt_only_max_tokens_1",
            "records": records,
        },
        indent=2,
    )
    + "\n"
)
