#!/usr/bin/env python3
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

port = int(sys.argv[1])
prompt = json.loads(Path(sys.argv[2]).read_text())
out = Path(sys.argv[3])
body = json.dumps(
    {
        "prompt": prompt["ids"],
        "max_tokens": 8,
        "stream": False,
        "ignore_eos": True,
        "temperature": 0,
        "cache_prompt": False,
        "return_tokens": True,
    }
).encode()
with urllib.request.urlopen(
    f"http://127.0.0.1:{port}/completions", data=body, timeout=120
) as response:
    payload = json.loads(response.read())
tokens = payload.get("tokens") or []
if len(tokens) != 8:
    raise RuntimeError(f"expected eight tokens, got {len(tokens)}")
if int(payload.get("timings", {}).get("prompt_n", -1)) != 978:
    raise RuntimeError("reference prompt_n mismatch")
stream = hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]
repeats = "yes" if len(set(tokens)) < len(tokens) else "no"
result = {
    "run": "R161b",
    "first8": tokens,
    "stream_sha": stream,
    "repeats": repeats,
    "distinct_count": len(set(tokens)),
    "prediction_honored": repeats == "no",
    "evictions_per_rep": "NA_REFERENCE_ENGINE",
    "http_payload": payload,
}
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(
    json.dumps(
        {
            "first8": tokens,
            "stream_sha": stream,
            "repeats": repeats,
            "prediction_honored": repeats == "no",
            "prompt_n": 978,
        },
        sort_keys=True,
    )
)
