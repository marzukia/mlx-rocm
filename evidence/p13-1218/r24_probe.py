#!/usr/bin/env python3
"""ROUND 24: one 978-token application call per rep, plain or profiled."""

import hashlib
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

N_REPS = 10


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r24_probe.py plain|profile MODEL_SRC OUT_DIR")
    arm, model_src, out_dir = sys.argv[1:]
    if arm not in {"plain", "profile"}:
        raise SystemExit(f"unknown arm {arm}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    model, tok, _md = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError("prompt length is not 978: %d" % len(ids))  # noqa: UP031
    prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    B(
        "R24-ENV",
        "arm=%s prompt_tokens=978 reps=%d model=%s clock=monotonic_ns"  # noqa: UP031
        % (arm, N_REPS, model_src),
    )
    records = []
    for rep in range(N_REPS):
        start_ns = time.monotonic_ns()
        B("R24-REP-START", "arm=%s rep=%d start_ns=%d" % (arm, rep, start_ns))  # noqa: UP031
        active_before = mx.get_active_memory()
        t0 = time.perf_counter()
        tokens = R.identity_run(model, tok, ids, 1)
        wall = time.perf_counter() - t0
        active_after = mx.get_active_memory()
        end_ns = time.monotonic_ns()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "wall_ms": wall * 1000,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "active_before_bytes": active_before,
            "active_after_bytes": active_after,
            "stream_sha": sha_stream(tokens),
        }
        records.append(record)
        B(
            "R24-REP-END",
            "arm=%s rep=%d wall_ms=%.3f start_ns=%d end_ns=%d active_before_bytes=%d active_after_bytes=%d stream_sha=%s"  # noqa: UP031
            % (
                arm,
                rep,
                record["wall_ms"],
                start_ns,
                end_ns,
                active_before,
                active_after,
                record["stream_sha"],
            ),
        )
    steady = [r for r in records if not r["cold"]]
    walls = [r["wall_ms"] for r in steady]
    B(
        "R24-STEADY",
        "arm=%s n=%d median_ms=%.3f spread_ms=%.3f"  # noqa: UP031
        % (arm, len(walls), statistics.median(walls), max(walls) - min(walls)),
    )
    payload = {
        "arm": arm,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "reps": records,
        "steady": {
            "n": len(walls),
            "median_ms": statistics.median(walls),
            "spread_ms": max(walls) - min(walls),
            "walls_ms": walls,
        },
    }
    (out / (arm + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    B("R24-DONE", f"arm={arm} run_rc=0")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        B(
            "R24-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        sys.exit(1)
