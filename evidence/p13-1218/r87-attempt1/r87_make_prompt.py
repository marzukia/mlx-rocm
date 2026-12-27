#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

repo = Path(os.environ["R87_REPO"]).resolve()
os.chdir(repo)
sys.path.insert(0, str(repo / "harness"))
import run as R

model, tok, _ = R.load_engine(os.environ["R87_MODEL_SRC"])
text = (repo / "harness/battery/identity_prompt.txt").read_text()
ids = R.encode(tok, text, chat=True)
if len(ids) != 978:
    raise RuntimeError(f"expected 978 application tokens, got {len(ids)}")
payload = {
    "prompt_tokens": len(ids),
    "prompt_sha256": hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest(),
    "ids": ids,
}
Path(sys.argv[1]).write_text(json.dumps(payload) + "\n")
print(f"R87_PROMPT tokens={len(ids)} sha256={payload['prompt_sha256']}")
