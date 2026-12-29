#!/usr/bin/env python3
"""Execute the banked reading-board probe with R264 runtime settings."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(
    os.environ.get("RB_REPO", str(Path(__file__).resolve().parents[1]))
).resolve()
os.environ["RB_REPO"] = str(REPO)
BOARD_REL = "evidence/p13-1218/reading_board.py"
BOARD = REPO / BOARD_REL


def md5_bytes(data):
    return hashlib.md5(data).hexdigest()


def md5_file(path):
    return md5_bytes(Path(path).read_bytes())


def tracked_md5(relative):
    return md5_bytes(
        subprocess.check_output(["git", "-C", str(REPO), "show", f"HEAD:{relative}"])
    )


def verify_instrument():
    head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    relatives = [
        BOARD_REL,
        "evidence/p13-1218/reading_board_run.sh",
        "evidence/p13-1218/reading_board_finalize.py",
        "scripts/r267_probe.py",
        "scripts/r267_run.sh",
        "scripts/r267_finalize.py",
    ]
    for relative in relatives:
        path = REPO / relative
        runtime = md5_file(path)
        tracked = tracked_md5(relative)
        match = runtime == tracked
        print(
            f"R267-EXECUTED label={relative} path={path} md5={runtime} tracked_md5={tracked} head={head} match={str(match).lower()}",
            flush=True,
        )
        if not match:
            diff = subprocess.run(
                ["git", "-C", str(REPO), "diff", "HEAD", "--", relative],
                text=True,
                capture_output=True,
                check=False,
            )
            print("R267-DIFF " + relative, flush=True)
            print(diff.stdout, flush=True)
            raise RuntimeError("R267 instrument mismatch: " + relative)


def transform_source():
    source = BOARD.read_text()
    replacements = [
        (
            'EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"',
            'EXPECTED_SO_MD5 = os.environ.get("R267_EXPECTED_SO_MD5", "7f741814096164ab1883328c11882965")',
        ),
        (
            'os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = "0"',
            'os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = os.environ["R264_RELEASE"]',
        ),
        (
            "release=0 gen_tokens=0 prompt_tokens=",
            "release=%s gen_tokens=%s prompt_tokens=",
        ),
        (
            "            cache_md5,\n            len(ids),",
            '            cache_md5,\n            os.environ["R264_RELEASE"],\n            int(os.environ["R264_GEN_TOKENS"]),\n            len(ids),',
        ),
        (
            "tokens = R.identity_run(model, tok, ids, 0)",
            'tokens = R.identity_run(model, tok, ids, int(os.environ["R264_GEN_TOKENS"]))',
        ),
        (
            '        "face": face,\n        "model_src": model_src,',
            '        "face": face,\n        "process_id": os.environ.get("R264_PROCESS_ID", "unknown"),\n        "arm": os.environ.get("R264_ARM", "unknown"),\n        "model_src": model_src,',
        ),
        (
            '        "release_knob": "0",\n        "gen_tokens": 0,',
            '        "release_knob": os.environ["R264_RELEASE"],\n        "gen_tokens": int(os.environ["R264_GEN_TOKENS"]),',
        ),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("R264 source substitution count is not one: " + old)
        source = source.replace(old, new)
    return source


def write_error(face, exc):
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "face": face,
        "process_id": os.environ.get("R264_PROCESS_ID", "unknown"),
        "arm": os.environ.get("R264_ARM", "unknown"),
        "valid": False,
        "status": "ERROR",
        "error": f"{type(exc).__name__}: {str(exc)[:500]}",
    }
    (out / (face + ".json")).write_text(json.dumps(payload, indent=2) + "\n")


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r267_probe.py FACE MODEL_SRC OUT_DIR")
    if os.environ.get("R264_RELEASE") not in {"0", "1"}:
        raise RuntimeError("R264_RELEASE must be 0 or 1")
    if os.environ.get("R264_GEN_TOKENS") not in {"0", "8"}:
        raise RuntimeError("R264_GEN_TOKENS must be 0 or 8")
    verify_instrument()
    source = transform_source()
    print(
        "R267-WRAPPER path={} md5={} release={} gen_tokens={} process_id={} arm={}".format(
            Path(__file__).resolve(),
            md5_file(__file__),
            os.environ["R264_RELEASE"],
            os.environ["R264_GEN_TOKENS"],
            os.environ.get("R264_PROCESS_ID", "unknown"),
            os.environ.get("R264_ARM", "unknown"),
        ),
        flush=True,
    )
    try:
        exec(  # noqa: S102
            compile(source, str(BOARD), "exec"),
            {"__name__": "__main__", "__file__": str(BOARD), "__package__": None},
        )
    except SystemExit:
        raise
    except Exception as exc:
        write_error(sys.argv[1], exc)
        raise


if __name__ == "__main__":
    main()
