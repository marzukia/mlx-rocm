#!/usr/bin/env python3
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        return 2
    shipped = json.loads(Path(sys.argv[1]).read_text())
    candidate = json.loads(Path(sys.argv[2]).read_text())
    keys = ("generated_token_ids", "stream_sha", "logits_sha256", "last_logits_shape")
    differences = []
    for key in keys:
        a = shipped.get("output_gate", {}).get(key)
        b = candidate.get("output_gate", {}).get(key)
        if a != b:
            differences.append({"key": key, "shipped": a, "candidate": b})
    if shipped.get("prompt_sha256") != candidate.get("prompt_sha256"):
        differences.append({"key": "prompt_sha256"})
    if differences:
        print("SHIPPED_OUTPUT_GATE=FAIL " + json.dumps(differences, sort_keys=True))
        return 1
    print(
        "SHIPPED_OUTPUT_GATE=PASS "
        + json.dumps(
            {
                "logits_sha256": shipped["output_gate"]["logits_sha256"],
                "stream_sha": shipped["output_gate"]["stream_sha"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
