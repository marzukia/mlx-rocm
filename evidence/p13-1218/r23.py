#!/usr/bin/env python3
"""ROUND 23: one warm session, five alternating application/reference pairs."""

import ctypes
import hashlib
import importlib.metadata as _md
import json
import os
import statistics
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

PAIRS = 5
COUNTER_OFFSETS = {
    "hits": 0x7D769F8,
    "inserts": 0x7D76A10,
    "evictions": 0x7D76A28,
    "cache_peak": 0x7D76A50,
    "cap": 0x7D76A58,
    "effective_cap": 0x7D76B98,
}


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def so_path():
    if getattr(mx, "__file__", None):
        return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    return Path(mx.__path__[0]) / "lib" / "libmlx.so"


def so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


BASE = so_base()


def counter(name):
    return ctypes.c_uint64.from_address(BASE + COUNTER_OFFSETS[name]).value


def snapshot():
    return {name: counter(name) for name in COUNTER_OFFSETS}


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def ref_request(server_url, prompt_ids, tag):
    body = json.dumps(
        {
            "prompt": prompt_ids,
            "max_tokens": 1,
            "stream": False,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
        }
    ).encode()
    t0 = time.perf_counter()
    with urllib.request.urlopen(
        server_url + "/completions", data=body, timeout=120
    ) as response:
        payload = json.loads(response.read())
    http_wall = time.perf_counter() - t0
    timings = payload.get("timings", {})
    if int(timings.get("prompt_n", -1)) != 978:
        raise RuntimeError(
            "reference prompt_n is not 978: {!r}".format(timings.get("prompt_n"))
        )
    if timings.get("prompt_ms") is None:
        raise RuntimeError(f"reference prompt_ms missing: {timings!r}")
    B(
        "L23-REF-REP",
        "{} prompt_n={} prompt_ms={:.3f} predicted_ms={} cache_n={} tokens_predicted={} http_wall_ms={:.3f}".format(
            tag,
            timings.get("prompt_n"),
            float(timings["prompt_ms"]),
            timings.get("predicted_ms"),
            timings.get("cache_n"),
            timings.get("tokens_predicted"),
            http_wall * 1000,
        ),
    )
    return {
        "wall": float(timings["prompt_ms"]) / 1000.0,
        "prompt_n": int(timings["prompt_n"]),
        "prompt_ms": float(timings["prompt_ms"]),
        "predicted_ms": timings.get("predicted_ms"),
        "cache_n": timings.get("cache_n"),
        "tokens_predicted": timings.get("tokens_predicted"),
        "http_wall_ms": http_wall * 1000,
    }


def our_rep(model, tok, ids, pair):
    before = snapshot()
    active_before = mx.get_active_memory()
    t0 = time.perf_counter()
    tokens = R.identity_run(model, tok, ids, 1)
    wall = time.perf_counter() - t0
    after = snapshot()
    active_after = mx.get_active_memory()
    B(
        "L23-OUR-REP",
        "pair=%d wall_ms=%.3f hits=%d inserts=%d evictions=%d cache_peak=%d cap=%d effective_cap=%d active_before_bytes=%d active_after_bytes=%d stream_sha=%s"  # noqa: UP031
        % (
            pair,
            wall * 1000,
            after["hits"] - before["hits"],
            after["inserts"] - before["inserts"],
            after["evictions"] - before["evictions"],
            after["cache_peak"],
            after["cap"],
            after["effective_cap"],
            active_before,
            active_after,
            sha_stream(tokens),
        ),
    )
    return {"wall": wall}


def main():
    model_src = sys.argv[1]
    server_url = sys.argv[2].rstrip("/")
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    os.environ.pop("MLX_ROCM_LAST_POS_DEBUG", None)
    model, tok, _ = R.load_engine(model_src)
    try:
        mlx_v = _md.version("mlx")
    except Exception:  # noqa: BLE001
        mlx_v = "n/a"
    try:
        lm_v = _md.version("mlx-lm")
    except Exception:  # noqa: BLE001
        lm_v = "n/a"
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError("application prompt length is not 978: %d" % len(ids))  # noqa: UP031
    B(
        "L23-ENV",
        f"venv={sys.prefix} so_md5={md5_file(so_path())} wheel={mlx_v} mlx-lm={lm_v} model={model_src} reference={server_url}",
    )
    B(
        "L23-PROMPT",
        "application_prompt_tokens=%d reference_prompt_tokens=978 pairs=%d"  # noqa: UP031
        % (len(ids), PAIRS),
    )

    # One unmeasured warmup, then the existing eight-token full-sequence gate.
    R.identity_run(model, tok, ids, 8)
    gate_tokens = R.identity_run(model, tok, ids, 8)
    pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
    expected = pin["tokens"][: len(gate_tokens)]
    divergence = next(
        (i for i, (a, b) in enumerate(zip(gate_tokens, expected)) if a != b),
        None,
    )
    gate_match = gate_tokens == expected
    B(
        "L23-OUTPUT-GATE",
        "generated_ids=%s count=%d pin_ids=%s match=%s first_divergence=%s"  # noqa: UP031
        % (gate_tokens, len(gate_tokens), expected, gate_match, divergence),
    )
    if not gate_match:
        B("L23-GATE-FAIL", "full-sequence gate mismatch; no parity class assigned")
        sys.exit(2)

    for warm in range(2):
        ref_request(server_url, ids, "warm%d" % warm)  # noqa: UP031

    our_records = []
    ref_records = []
    for pair in range(PAIRS):
        if pair % 2 == 0:
            our_records.append(our_rep(model, tok, ids, pair))
            ref_records.append(ref_request(server_url, ids, "pair%d" % pair))  # noqa: UP031
        else:
            ref_records.append(ref_request(server_url, ids, "pair%d" % pair))  # noqa: UP031
            our_records.append(our_rep(model, tok, ids, pair))

    our_walls = [r["wall"] for r in our_records]
    ref_walls = [r["wall"] for r in ref_records]
    deltas = [o - r for o, r in zip(our_walls, ref_walls)]
    B(
        "L23-SUMMARY",
        "our_median_ms={:.3f} ref_prompt_median_ms={:.3f} our_spread_ms={:.3f} ref_spread_ms={:.3f} paired_delta_ms={} paired_delta_spread_ms={:.3f}".format(
            statistics.median(our_walls) * 1000,
            statistics.median(ref_walls) * 1000,
            (max(our_walls) - min(our_walls)) * 1000,
            (max(ref_walls) - min(ref_walls)) * 1000,
            ["%.3f" % (d * 1000) for d in deltas],
            (max(deltas) - min(deltas)) * 1000,
        ),
    )
    B("L23-DONE", "run_rc=0")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        B(
            "L23-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        sys.exit(1)
