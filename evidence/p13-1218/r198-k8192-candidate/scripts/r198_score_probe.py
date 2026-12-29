#!/usr/bin/env python3
"""One R179 arm: five prompt-only reps and one output gate."""

import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(os.environ["R179_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))
import run as R
from mlx_lm.generate import make_prompt_cache


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def path_counts(text):
    counts = {}
    qmv_m = {}
    for line in text.splitlines():
        if "[qmm-path]" not in line:
            continue
        parts = line.split("[qmm-path]", 1)[1].strip().split()
        if not parts:
            continue
        key = "qmm:" + parts[0]
        counts[key] = counts.get(key, 0) + 1
        if parts[0] == "QMV":
            for part in parts[1:]:
                if part.startswith("M="):
                    value = part.split("=", 1)[1]
                    qmv_m[value] = qmv_m.get(value, 0) + 1
    return counts, qmv_m


def prompt_rep(model, ids, rep, label):
    saved_fd = os.dup(2)
    start_ns = time.monotonic_ns()
    error = None
    try:
        with tempfile.TemporaryFile() as capture:
            os.dup2(capture.fileno(), 2)
            try:
                prompt_cache = make_prompt_cache(model)
                prompt = mx.array([list(ids)], dtype=mx.int32)
                model(prompt, cache=prompt_cache)
                mx.eval([c.state for c in prompt_cache])
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
            finally:
                os.dup2(saved_fd, 2)
                capture.seek(0)
                captured = capture.read().decode(errors="replace")
    finally:
        os.close(saved_fd)
    end_ns = time.monotonic_ns()
    counts, qmv_m = path_counts(captured)
    gemm_decide = [line for line in captured.splitlines() if "[gemm-decide]" in line]
    gemm_k_split = [line for line in captured.splitlines() if "[gemm-k-split]" in line]
    layout_lines = [
        line
        for line in captured.splitlines()
        if "[wmma-layout]" in line
        or "[rescale-batch]" in line
        or "[attention-split-key]" in line
    ]
    return {
        "rep": rep,
        "label": label,
        "prompt_tokens": len(ids),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "wall_ms": (end_ns - start_ns) / 1e6,
        "generated_token_ids": [],
        "stream_sha": sha_stream([]),
        "qmm_path_lines": sum(counts.values()),
        "path_counts": counts,
        "qmv_m_values": qmv_m,
        "gemm_decide": gemm_decide,
        "gemm_k_split": gemm_k_split,
        "layout_lines": layout_lines,
        "captured_sha256": hashlib.sha256(captured.encode()).hexdigest(),
        "error": error,
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r179_probe.py MODEL_SRC OUT_JSON")
    model_src, out_name = sys.argv[1:]
    out = Path(out_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    label = os.environ.get("R179_LABEL", out.stem)
    expected_md5 = os.environ["R179_EXPECTED_SO_MD5"]
    reference = json.loads(Path(os.environ["R179_OUTPUT_REFERENCE"]).read_text())
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {expected_md5}")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978 or prompt_sha(ids) != reference["prompt_sha256"]:
        raise RuntimeError("graded prompt mismatch")
    repo_head = (
        __import__("subprocess")
        .check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True)
        .strip()
    )
    flag_on = os.environ.get("R179_FLAG_ON") == "1"
    retile_enabled = os.environ.get("MLX_ROCM_RETILE_ATTENTION") == "1"
    reps = []
    for rep in range(5):
        record = prompt_rep(model, ids, rep, label)
        reps.append(record)
        print(
            "R179-REP "
            + json.dumps(
                {
                    "label": label,
                    "rep": rep,
                    "wall_ms": record["wall_ms"],
                    "qmm_path_lines": record["qmm_path_lines"],
                    "error": record["error"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if record["error"]:
            break
    for record in reps:
        for line in record.get("layout_lines", []):
            print("R192-LAYOUT " + line, flush=True)
        for line in record.get("gemm_k_split", []):
            print("R198-LAUNCH " + line, flush=True)
    tokens = []
    logits_sha = None
    logits_shape = None
    output_error = None
    try:
        tokens = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        array = np.array(last)
        logits_sha = hashlib.sha256(array.tobytes()).hexdigest()
        logits_shape = list(array.shape)
        np.save(out.parent / f"logits_{label}.npy", array)
    except Exception as exc:  # noqa: BLE001
        output_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    expected = reference["output_gate"]
    token_match = tokens == expected["generated_token_ids"]
    logits_match = logits_sha == expected["logits_sha256"]
    output_gate = {
        "status": (
            "PASS" if token_match and logits_match and not output_error else "FAIL"
        ),
        "token_stream_match": token_match,
        "logits_checksum_match": logits_match,
        "generated_token_ids": tokens,
        "stream_sha": sha_stream(tokens),
        "reference_stream_sha": expected["stream_sha"],
        "logits_sha256": logits_sha,
        "reference_logits_sha256": expected["logits_sha256"],
        "last_logits_shape": logits_shape,
        "error": output_error,
    }
    walls = [r["wall_ms"] for r in reps if not r["error"]]
    payload = {
        "status": "COMPLETE" if len(reps) == 5 and not output_error else "ERROR",
        "label": label,
        "face": "phi4-mini",
        "job_form": "PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE",
        "flag": "MLX_ROCM_QMV_USE_WARP",
        "flag_on": flag_on,
        "path_trace": "MLX_ROCM_QMM_PATH_TRACE=1",
        "repo_head": repo_head,
        "wheel_so_md5": wheel_md5,
        "wheel_path": str(so_path()),
        "resolved_model": str(model_dir),
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "reps": reps,
        "retile_flag": os.environ.get("MLX_ROCM_RETILE_ATTENTION", "0"),
        "retile_enabled": retile_enabled,
        "route_layout_lines": [
            line for record in reps for line in record.get("layout_lines", [])
        ],
        "launch_lines": [
            line for record in reps for line in record.get("gemm_k_split", [])
        ],
        "median_ms": statistics.median(walls) if walls else None,
        "cold_excluded_median_ms": (
            statistics.median(walls[1:]) if len(walls) > 1 else None
        ),
        "output_gate": output_gate,
        "complete": len(reps) == 5 and not any(r["error"] for r in reps),
        "output_gate_passed": output_gate["status"] == "PASS",
        "reference": {
            "source": os.environ["R179_OUTPUT_REFERENCE"],
            "stream_sha": expected["stream_sha"],
            "logits_sha256": expected["logits_sha256"],
        },
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"R179-ARM-DONE label={label} rc={0 if payload['complete'] else 2} "
        f"output_gate={output_gate['status']} median_ms={payload['median_ms']}",
        flush=True,
    )
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "ERROR",
            "label": os.environ.get("R179_LABEL", out.stem),
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            "complete": False,
            "output_gate_passed": False,
        }
        out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"R179-ERROR label={payload['label']} {payload['error']}", flush=True)
        sys.exit(1)
