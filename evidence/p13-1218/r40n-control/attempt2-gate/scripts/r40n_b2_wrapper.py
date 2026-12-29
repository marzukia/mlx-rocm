#!/usr/bin/env python3
"""Run the tracked B probe with max_tokens=2 for the R40n instrument control."""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

TRACKED = Path(os.environ["R40N_TRACKED_B_PROBE"])


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


spec = importlib.util.spec_from_file_location("r40n_tracked_b_probe", TRACKED)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
repo = Path(os.environ["R70_REPO"])
sys.path.insert(0, str(repo / "harness"))
import run as harness_run

original_identity_run = harness_run.identity_run


def identity_run_with_two_tokens(model, tok, ids, gen_tokens):
    if gen_tokens == 1:
        gen_tokens = 2
    return original_identity_run(model, tok, ids, gen_tokens)


harness_run.identity_run = identity_run_with_two_tokens
print(
    f"R40N-MAX2-OVERRIDE tracked_driver={TRACKED} tracked_md5={md5(TRACKED)} wrapper_md5={md5(Path(__file__))}",
    flush=True,
)
rc = module.main()
out = Path(sys.argv[3])
face = sys.argv[1]
payload_path = out / f"{face}-unprofiled.json"
if payload_path.exists():
    payload = json.loads(payload_path.read_text())
    payload["job_form"] = "identity_run_gen_tokens_2"
    payload["max_tokens"] = 2
    payload["tracked_driver_md5"] = md5(TRACKED)
    payload["wrapper_md5"] = md5(Path(__file__))
    payload_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"R40N-MAX2-PAYLOAD path={payload_path} job_form=identity_run_gen_tokens_2 max_tokens=2",
        flush=True,
    )
raise SystemExit(rc)
