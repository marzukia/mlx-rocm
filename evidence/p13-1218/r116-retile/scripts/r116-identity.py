#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

repo = Path(os.environ["R70_REPO"]).resolve()
sys.path.insert(0, str(repo / "harness"))
import run as R

library = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
wheel_md5 = hashlib.md5(library.read_bytes()).hexdigest()
expected = os.environ["R116_EXPECTED_SO_MD5"]
if wheel_md5 != expected:
    raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {expected}")
model, tok, _ = R.load_engine(os.environ["R116_MODEL"])
text = (repo / "harness/battery/identity_prompt.txt").read_text()
ids = R.encode(tok, text, chat=True)
logits = model(mx.array([ids], dtype=mx.int32))
last = logits[:, -1, :]
mx.eval(last)
arr = np.array(last)
out = Path(os.environ["R116_IDENTITY_OUT"])
np.save(out, arr)
print(
    "R116-IDENTITY-ARM "
    + json.dumps(
        {
            "flag": "MLX_ROCM_RETILE_ATTENTION",
            "flag_value": os.environ.get("MLX_ROCM_RETILE_ATTENTION", "0"),
            "wheel_md5": wheel_md5,
            "resolved_library_path": str(library),
            "logits_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "logits_shape": list(arr.shape),
            "output": str(out),
        },
        sort_keys=True,
    ),
    flush=True,
)
