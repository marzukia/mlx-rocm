#!/usr/bin/env python3
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def main():
    if len(sys.argv) != 3:
        return 2
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    keys = (
        "generated_token_ids",
        "stream_sha",
        "logits_sha256",
        "last_logits_shape",
    )
    differences = []
    for key in keys:
        av = a.get("output_gate", {}).get(key)
        bv = b.get("output_gate", {}).get(key)
        if av != bv:
            differences.append({"key": key, "a": av, "b": bv})
    for key in ("prompt_sha256", "wheel_so_md5", "repo_head"):
        if a.get(key) != b.get(key):
            differences.append({"key": key, "a": a.get(key), "b": b.get(key)})
    if differences:
        print("OUTPUT_GATE=FAIL " + json.dumps(differences, sort_keys=True))
        return 1
    print(
        "OUTPUT_GATE=PASS "
        + json.dumps(
            {
                "stream_sha": a["output_gate"]["stream_sha"],
                "logits_sha256": a["output_gate"]["logits_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
