#!/usr/bin/env python3
"""R425 zero-card prompt gate; names the graded form from the PR board artifact."""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = {
    False: (996, "13dfa6fb98fc7b0ad82f75144496ffe35a486887e3dec82fd2cf6f1b28857d3f"),
    True: (1005, "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6"),
}
EXPECTED_WHEEL = "30e465268d539206082cfb8a48d07702"


def digest(ids):
    return hashlib.sha256((" ".join(map(str, ids)).encode())).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r425_tokenize.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    repo = Path(os.environ["R425_REPO"]).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R
    from transformers import AutoTokenizer

    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_src)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    rows = {}
    for chat in (False, True):
        ids = R.encode(tokenizer, text, chat=chat)
        count, expected_digest = EXPECTED[chat]
        actual_digest = digest(ids)
        if len(ids) != count or actual_digest != expected_digest:
            raise RuntimeError(
                f"prompt gate failed chat={chat}: tokens={len(ids)} digest={actual_digest}"
            )
        rows["chat-wrapped" if chat else "unwrapped"] = {
            "chat": chat,
            "prompt_tokens": len(ids),
            "prompt_sha256": actual_digest,
            "prompt_ids": ids,
        }
    board_path = Path(os.environ["R425_BOARD_JSON"])
    board = json.loads(board_path.read_text())
    matches = [
        name
        for name, row in rows.items()
        if row["prompt_tokens"] == board.get("prompt_tokens")
        and board.get("wheel_so_md5") == EXPECTED_WHEEL
        and board.get("gen_tokens") == 0
    ]
    if matches != ["chat-wrapped"]:
        raise RuntimeError(f"graded form not proven by board artifact: {matches}")
    graded = rows["chat-wrapped"]
    payload = {
        "status": "PASS",
        "session_start_utc": datetime.now(timezone.utc).isoformat(),
        "repo": str(repo),
        "model_src": model_src,
        "board_artifact": str(board_path),
        "board_evidence": {
            "prompt_tokens": board.get("prompt_tokens"),
            "wheel_so_md5": board.get("wheel_so_md5"),
            "gen_tokens": board.get("gen_tokens"),
        },
        "graded_form": "chat-wrapped",
        "graded_prompt_tokens": graded["prompt_tokens"],
        "graded_prompt_sha256": graded["prompt_sha256"],
        "forms": rows,
    }
    (out / "tokenization-gate.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, row in rows.items():
        print(
            f"R425-TOKENIZATION form={name} prompt_tokens={row['prompt_tokens']} "
            f"prompt_sha256={row['prompt_sha256']}"
        )
    print(
        f"R425-GRADED-FORM form=chat-wrapped prompt_tokens={graded['prompt_tokens']} "
        f"prompt_sha256={graded['prompt_sha256']} evidence={board_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
