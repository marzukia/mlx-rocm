#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path


def digest(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_prompts.py SOURCE_978_JSON OUTPUT_DIR")
    source_path = Path(sys.argv[1])
    output = Path(sys.argv[2])
    source = json.loads(source_path.read_text())
    ids = source["ids"]
    if len(ids) != 978 or digest(ids) != source["prompt_sha256"]:
        raise RuntimeError("source prompt is not the banked 978-token prompt")
    output.mkdir(parents=True, exist_ok=True)
    prompts = {
        489: (ids[:489], "prefix_of_banked_978"),
        978: (ids, "banked_978_unchanged"),
        1467: (ids + ids[:489], "banked_978_plus_first_489"),
    }
    for length, (prompt_ids, construction) in prompts.items():
        if len(prompt_ids) != length:
            raise RuntimeError(f"prompt length mismatch: {len(prompt_ids)} != {length}")
        payload = {
            "prompt_tokens": length,
            "prompt_sha256": digest(prompt_ids),
            "construction": construction,
            "source_prompt_sha256": source["prompt_sha256"],
            "ids": prompt_ids,
        }
        path = output / f"phi4-{length}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"R158_PROMPT length={length} sha256={payload['prompt_sha256']} path={path}"
        )


if __name__ == "__main__":
    main()
