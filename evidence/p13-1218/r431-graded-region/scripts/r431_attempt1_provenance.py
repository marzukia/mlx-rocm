#!/usr/bin/env python3
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = [
    root / "phi4-mini/B1/phi4-mini-unprofiled.json",
    root / "llama31-8b/B/llama31-8b-unprofiled.json",
    root / "gemma-4-e4b/B/gemma-4-e4b-unprofiled.json",
    root / "nemotron-e4b/B/nemotron-e4b-unprofiled.json",
]
for path in files:
    data = json.loads(path.read_text())
    print(
        "R431_ATTEMPT1_PROVENANCE face=%s arm=%s median_ms=%.9f prompt_tokens=%s prompt_sha256=%s"
        % (
            data["face"],
            path.parent.name,
            data["steady"]["median_ms"],
            data["prompt_tokens"],
            data["prompt_sha256"],
        )
    )
