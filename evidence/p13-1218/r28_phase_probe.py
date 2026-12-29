#!/usr/bin/env python3
"""R28 same-wheel phi4-mini phase probe, one arm per process."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ["R28_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def emit(tag, payload):
    print(f"R28-{tag} {json.dumps(payload, sort_keys=True)}", flush=True)


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r28_phase_probe.py MODEL_SRC ARM OUT_DIR")
    model_src, arm, out_arg = sys.argv[1:]
    if arm not in {"control", "instrumented"}:
        raise RuntimeError(f"unsupported arm {arm}")
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R28_EXPECTED_SO_MD5"]
    actual_md5 = md5_file(so_path())
    if actual_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {actual_md5} != {expected_md5}")
    if arm == "control":
        if "R28_PHASE" in os.environ or "FA_PROFILE" in os.environ:
            raise RuntimeError("control profiling environment is not clear")
    elif os.environ.get("R28_PHASE") != "1" or "FA_PROFILE" in os.environ:
        raise RuntimeError("instrumented profiling environment is wrong")
    for name in ("MLX_ROCM_LAST_POS_LOGITS", "MLX_ROCM_LAST_POS_DEBUG"):
        os.environ.pop(name, None)
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    model, tok, model_dir = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError(f"prompt length mismatch: {len(ids)}")
    repo_head = (
        __import__("subprocess")
        .check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True)
        .strip()
    )
    emit(
        "ENV",
        {
            "arm": arm,
            "wheel_md5": actual_md5,
            "repo_head": repo_head,
            "prompt_tokens": len(ids),
            "model": str(model_dir),
            "r28_phase": os.environ.get("R28_PHASE", "absent"),
            "reps": int(os.environ.get("R28_REPS", "3")),
        },
    )
    records = []
    reps = int(os.environ.get("R28_REPS", "3"))
    for rep in range(reps):
        start_ns = time.perf_counter_ns()
        started = time.perf_counter()
        try:
            tokens = R.identity_run(model, tok, ids, 1)
            wall_ms = (time.perf_counter() - started) * 1000
            record = {
                "rep": rep,
                "cold": rep == 0,
                "start_ns": start_ns,
                "end_ns": time.perf_counter_ns(),
                "wall_ms": wall_ms,
                "generated_token_ids": tokens,
                "stream_sha": stream_sha(tokens),
            }
        except Exception as exc:  # noqa: BLE001
            record = {
                "rep": rep,
                "cold": rep == 0,
                "start_ns": start_ns,
                "end_ns": time.perf_counter_ns(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        records.append(record)
        emit("REP", {"arm": arm, **record})
    output_gate = {}
    if arm == "instrumented":
        # The output-pin pass is outside the timed phase population.
        os.environ["R28_PHASE"] = "0"
    try:
        tokens = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        array = np.array(last)
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        output_gate = {
            "generated_token_ids": tokens,
            "stream_sha": stream_sha(tokens),
            "logits_sha256": digest,
            "last_logits_shape": list(last.shape),
            "pass": tokens == [976, 88835, 540, 52186, 382, 261, 9800, 3675]
            and stream_sha(tokens) == EXPECTED_STREAM_8
            and digest == EXPECTED_LOGITS,
        }
    except Exception as exc:  # noqa: BLE001
        output_gate = {"error": f"{type(exc).__name__}: {exc}", "pass": False}
    finally:
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    valid = (
        all("error" not in row for row in records) and output_gate.get("pass") is True
    )
    payload = {
        "arm": arm,
        "wheel_md5": actual_md5,
        "repo_head": repo_head,
        "prompt_tokens": len(ids),
        "reps": records,
        "output_gate": output_gate,
        "valid": valid,
    }
    (out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    emit("ARM-DONE", {"arm": arm, "valid": valid, "output_gate": output_gate})
    return 0 if valid else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        (out_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"R28-ERROR {payload['error']}", flush=True)
        sys.exit(1)
