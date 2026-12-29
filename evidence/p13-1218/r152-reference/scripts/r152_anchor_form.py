#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

EXPECTED = 8448.6
TOLERANCE = 0.05
log_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
text = log_path.read_text(errors="replace")
matches = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", text)
if not matches:
    raise RuntimeError(f"no prompt timing in {log_path}")
wall_ms, prompt_n = matches[-1]
wall_ms = float(wall_ms)
prompt_n = int(prompt_n)
if prompt_n <= 0:
    raise RuntimeError(f"anchor-form prompt_n={prompt_n}, expected a positive count")
tok_s = prompt_n * 1000.0 / wall_ms
passed = abs(tok_s / EXPECTED - 1.0) <= TOLERANCE
result = {
    "status": "PASS" if passed else "FAIL",
    "form": "generation_attached_cli_n512_threads8",
    "prompt_n": prompt_n,
    "prompt_n_profiled_expected": 1022,
    "prompt_n_match": prompt_n == 1022,
    "prompt_form": "generation_attached_cli_raw_text",
    "generation_tokens": 512,
    "threads": 8,
    "prompt_ms": wall_ms,
    "tok_s": tok_s,
    "expected_tok_s": EXPECTED,
    "tolerance": TOLERANCE,
    "lower_tok_s": EXPECTED * (1.0 - TOLERANCE),
    "upper_tok_s": EXPECTED * (1.0 + TOLERANCE),
    "source_log": str(log_path),
}
out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print("R146-ANCHOR-FORM " + json.dumps(result, sort_keys=True), flush=True)
