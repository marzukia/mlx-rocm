#!/usr/bin/env python3
"""Standalone kernel-trace run.

Loads a model and runs one identity generation (no timing, no gates).
Intended to be executed under `rocprofv3 --kernel-trace` so the harness
can record WHICH kernels the backend actually dispatched for this model.
Usage: python kernel_trace.py <model-dir-or-slug> [n_tokens]
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import encode, identity_run, load_engine  # noqa: E402


def main():
    model_src = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    model, tokenizer, _ = load_engine(model_src)
    text = (HERE / "battery" / "identity_prompt.txt").read_text()
    ids = encode(tokenizer, text, chat=True)
    identity_run(model, tokenizer, ids, n)
    print(f"kernel-trace done ({n} tokens)")


if __name__ == "__main__":
    main()
