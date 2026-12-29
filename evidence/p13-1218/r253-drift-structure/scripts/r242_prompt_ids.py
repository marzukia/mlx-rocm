#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

repo = Path(os.environ["R242_CONTROL_REPO"]).resolve()
sys.path.insert(0, str(repo / "harness"))
import run as R
from transformers import AutoTokenizer

model_src = os.environ["R242_MODEL_SRC"]
tok = AutoTokenizer.from_pretrained(model_src)
text = (repo / "harness/battery/identity_prompt.txt").read_text()
ids = R.encode(tok, text, chat=True)
if len(ids) != 978:
    raise RuntimeError(f"prompt length is not 978: {len(ids)}")
sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
print(
    json.dumps(
        {"ids": ids, "prompt_tokens": len(ids), "prompt_sha256": sha}, sort_keys=True
    )
)
