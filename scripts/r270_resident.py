#!/usr/bin/env python3
"""Hold a named, comparable device allocation for the R270 control."""

import os
import sys
import time
from datetime import UTC, datetime

import mlx.core as mx

REQUESTED_BYTES = 209178624
allocation = mx.zeros((REQUESTED_BYTES,), dtype=mx.uint8)
mx.eval(allocation)
print(
    "R270-RESIDENT-READY pid=%d venv=%s bytes=%d start_iso=%s"  # noqa: UP031
    % (
        os.getpid(),
        sys.executable,
        REQUESTED_BYTES,
        datetime.now(UTC).isoformat(),
    ),
    flush=True,
)
while True:
    time.sleep(1)
