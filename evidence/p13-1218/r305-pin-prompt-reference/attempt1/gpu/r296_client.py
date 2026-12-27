#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["R296_REPO"] + "/harness")
import run as R

prompt = json.loads(Path(os.environ["R305_PROMPT_IDS"]).read_text())
ids = prompt["prompt_ids"]
if len(ids) != 1005:
    raise RuntimeError(f"prompt id count is {len(ids)}, expected 1005")
R.encode = lambda tokenizer, text, chat: ids
sys.path.insert(0, "<TMP>/r305-scripts-fd4e5540")
import r296_client_original as client

sys.exit(client.main())
