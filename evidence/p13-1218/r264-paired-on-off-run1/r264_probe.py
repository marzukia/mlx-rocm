#!/usr/bin/env python3
"""R264 settings wrapper around the unchanged reading-board probe."""

import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("RB_REPO", Path(__file__).resolve().parents[3]))
os.environ["RB_REPO"] = str(REPO)
INSTRUMENT = REPO / "evidence/p13-1218/reading_board.py"
spec = importlib.util.spec_from_file_location("r264_reading_board", INSTRUMENT)
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)

if len(sys.argv) != 6:
    raise SystemExit(
        "usage: r264_probe.py PROCESS MODEL_SRC OUT_DIR RELEASE GEN_TOKENS"
    )
process, model_src, out_dir, release, gen_tokens = sys.argv[1:]
if release not in ("0", "1") or gen_tokens not in ("0", "8"):
    raise SystemExit("R264 release must be 0 or 1 and gen_tokens must be 0 or 8")
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
result_path = out / f"{process}.json"
original_load_engine = board.R.load_engine
original_identity_run = board.R.identity_run


def load_engine_with_release(model_source):
    os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = release
    print(
        f"R264-CALL-ENV process={process} release={os.environ.get('MLX_ROCM_PREFILL_CACHE_RELEASE')} gen_tokens={gen_tokens}",
        flush=True,
    )
    return original_load_engine(model_source)


def identity_run_with_tokens(model, tokenizer, ids, ignored_tokens):
    return original_identity_run(model, tokenizer, ids, int(gen_tokens))


board.R.load_engine = load_engine_with_release
board.R.identity_run = identity_run_with_tokens
sys.argv = [str(INSTRUMENT), process, model_src, str(out)]
print(
    f"R264-ENV process={process} release={release} gen_tokens={gen_tokens} instrument_md5={board.md5_file(INSTRUMENT)}",
    flush=True,
)
try:
    rc = board.main()
except Exception as exc:  # noqa: BLE001
    result_path.write_text(
        json.dumps(
            {
                "face": process,
                "valid": False,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "release_knob": release,
                "gen_tokens": int(gen_tokens),
            },
            indent=2,
        )
        + "\n"
    )
    rc = 1
if result_path.exists():
    payload = json.loads(result_path.read_text())
    payload["release_knob"] = release
    payload["gen_tokens"] = int(gen_tokens)
    payload["identity_gate"] = "NONEMPTY" if int(gen_tokens) else "VACUOUS_EMPTY_INPUT"
    payload["r264_wrapper"] = {
        "process": process,
        "instrument": "reading_board.py",
        "instrument_md5": board.md5_file(INSTRUMENT),
        "release_knob": release,
        "gen_tokens": int(gen_tokens),
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"R264-RESULT process={process} rc={rc} path={result_path}", flush=True)
sys.exit(rc)
