#!/usr/bin/env python3
"""Hold a named device allocation for the R276 resident-size ladder."""

import json
import os
import sys
import time
from datetime import UTC, datetime

import mlx.core as mx


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r276_resident.py LABEL REQUESTED_BYTES passive|active")
    label, requested_text, mode = sys.argv[1:]
    requested = int(requested_text)
    if requested <= 0 or requested % 4 or mode not in {"passive", "active"}:
        raise SystemExit(
            "requested bytes must be a positive multiple of four; mode must be passive or active"
        )
    allocation = mx.zeros((requested // 4,), dtype=mx.uint32)
    mx.eval(allocation)
    payload = {
        "label": label,
        "pid": os.getpid(),
        "venv": sys.executable,
        "requested_bytes": requested,
        "mode": mode,
        "start_iso": datetime.now(UTC).isoformat(),
    }
    print("R276-RESIDENT-READY " + json.dumps(payload, sort_keys=True), flush=True)
    if mode == "active":
        while True:
            allocation = allocation + 1
            mx.eval(allocation)
            time.sleep(0.05)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
