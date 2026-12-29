#!/usr/bin/env python3
import json
import statistics
import sys
from pathlib import Path

EXPECTED = 9609.1
TOLERANCE = 0.05


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r143_anchor.py REFERENCE_UNPROFILED_JSON ANCHOR_JSON")
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    payload = json.loads(source.read_text())
    records = [
        row
        for row in payload.get("records", [])
        if not row.get("warmup") and row.get("prompt_n") == 978
    ]
    if not records:
        raise RuntimeError("no steady 978-token reference records")
    walls = [float(row["prompt_ms"]) for row in records]
    median_ms = statistics.median(walls)
    tok_s = 978000.0 / median_ms
    passed = abs(tok_s / EXPECTED - 1.0) <= TOLERANCE
    result = {
        "status": "PASS" if passed else "FAIL",
        "prompt_n": 978,
        "steady_n": len(records),
        "median_prompt_ms": median_ms,
        "tok_s": tok_s,
        "expected_tok_s": EXPECTED,
        "tolerance": TOLERANCE,
        "lower_tok_s": EXPECTED * (1.0 - TOLERANCE),
        "upper_tok_s": EXPECTED * (1.0 + TOLERANCE),
        "source": str(source),
    }
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("R143-ANCHOR " + json.dumps(result, sort_keys=True), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
