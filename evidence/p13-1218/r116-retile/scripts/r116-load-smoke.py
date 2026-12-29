#!/usr/bin/env python3
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


try:
    repo = Path(os.environ["R70_REPO"]).resolve()
    model_src = os.environ["R116_MODEL"]
    expected_md5 = os.environ["R116_EXPECTED_SO_MD5"]
    library = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(library)
    if wheel_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {expected_md5}")
    print(
        "R116-LOAD-IMPORT "
        + json.dumps(
            {
                "import_result": "OK",
                "wheel_md5": wheel_md5,
                "resolved_library_path": str(library),
                "mlx_file": str(Path(mx.__file__).resolve()),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    generate = importlib.import_module("mlx_lm.generate")
    model, tok, _ = R.load_engine(model_src)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    prompt_cache = generate.make_prompt_cache(model)
    logits = model(mx.array([ids], dtype=mx.int32), cache=prompt_cache)
    mx.eval(logits)
    print(
        "R116-LOAD-SMOKE "
        + json.dumps(
            {
                "import_result": "OK",
                "prefill_result": "OK",
                "wheel_md5": wheel_md5,
                "resolved_library_path": str(library),
                "prompt_tokens": len(ids),
                "logits_shape": list(logits.shape),
            },
            sort_keys=True,
        ),
        flush=True,
    )
except Exception as exc:
    print(
        "R116-LOAD-FAIL " + json.dumps({"error": f"{type(exc).__name__}: {exc}"}),
        flush=True,
    )
    raise
