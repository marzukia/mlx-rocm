#!/usr/bin/env python3
"""Apply a frozen prompt payload without changing the probe under test."""

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def main():
    idle_seconds = float(os.environ.get("R249_IDLE_S", "0"))
    if idle_seconds > 0:
        print(
            f"R249-IDLE-OUTSIDE-WALL seconds={idle_seconds} arm={os.environ.get('R249_ARM_ID', 'UNKNOWN')}",
            flush=True,
        )
        time.sleep(idle_seconds)
    probe_path = Path(os.environ["R40R_PROBE_PATH"])
    override_path = os.environ.get("R140_PROMPT_JSON") or os.environ.get(
        "R141_PROMPT_JSON"
    )
    repo = Path(os.environ["R70_REPO"]).resolve()
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    original_encode = R.encode
    payload = None
    if override_path:
        payload = json.loads(Path(override_path).read_text())
        ids = payload["ids"]
        if (
            len(ids) != payload["prompt_tokens"]
            or prompt_sha(ids) != payload["prompt_sha256"]
        ):
            raise RuntimeError("frozen prompt payload hash/count mismatch")

        def encode_with_frozen_prompt(tokenizer, text, chat):
            return list(ids)

        R.encode = encode_with_frozen_prompt
        print(
            "R40R-PROMPT-GATE "
            + json.dumps(
                {
                    "gate": "prompt_identity",
                    "condition": "override_ids_match_frozen_payload",
                    "override_path": override_path,
                    "prompt_tokens": len(ids),
                    "prompt_sha256": prompt_sha(ids),
                    "probe": str(probe_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    spec = importlib.util.spec_from_file_location("r40r_probe_under_test", probe_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load probe: {probe_path}")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    sys.argv[0] = str(probe_path)
    if payload is None:
        R.encode = original_encode
    return probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
