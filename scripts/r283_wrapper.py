#!/usr/bin/env python3
"""Run the frozen R115 timed path inside the R283 observation probe."""

import importlib.util
import json
import os
import sys
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


observation_path = Path(os.environ["R283_OBS_PROBE"]).resolve()
frozen_path = Path(os.environ["R283_FROZEN_PROBE"]).resolve()
observation = load_module("r283_observation_probe", observation_path)
frozen = load_module("r283_frozen_r115_probe", frozen_path)
original_identity = observation.R.identity_run


def identity_with_frozen_timed_path(model, tok, ids, gen_tokens):
    if gen_tokens == 1:
        tokens, _phases = frozen.timed_identity_run(model, tok, ids, gen_tokens)
        return tokens
    return original_identity(model, tok, ids, gen_tokens)


observation.R.identity_run = identity_with_frozen_timed_path
so_path = Path(observation.mx.__file__).resolve().parent / "lib" / "libmlx.so"
print(
    "R283-INSTRUMENT "
    + json.dumps(
        {
            "frozen_probe": str(frozen_path),
            "frozen_probe_md5": observation.md5_file(frozen_path),
            "observation_probe": str(observation_path),
            "observation_probe_md5": observation.md5_file(observation_path),
            "wheel_so": str(so_path),
            "wheel_so_md5": observation.md5_file(so_path),
            "timed_path": "frozen_r115_timed_identity_run",
            "generation_check_path": "original_harness_identity_run",
        },
        sort_keys=True,
    ),
    flush=True,
)
sys.exit(observation.main())
