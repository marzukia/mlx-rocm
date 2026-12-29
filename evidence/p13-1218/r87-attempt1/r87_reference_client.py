#!/usr/bin/env python3
import json
import sys
import time
import urllib.request
from pathlib import Path

url = sys.argv[1].rstrip("/")
out = Path(sys.argv[2])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ids = json.loads(Path(sys.argv[4]).read_text())["ids"]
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
    if prompt_n != 978:
        raise RuntimeError(f"reference prompt_n={prompt_n}, expected 978")
    records.append(
        {
            "index": index,
            "warmup": index == 0,
            "start_ns": start,
            "end_ns": end,
            "prompt_n": prompt_n,
            "prompt_ms": float(timings["prompt_ms"]),
            "http_wall_ms": http_wall_ms,
            "tokens_predicted": timings.get("tokens_predicted"),
        }
    )
    print(
        f"R87_REF index={index} prompt_n={prompt_n} prompt_ms={timings['prompt_ms']} http_wall_ms={http_wall_ms:.3f}"
    )
out.write_text(json.dumps({"records": records}, indent=2) + "\n")
