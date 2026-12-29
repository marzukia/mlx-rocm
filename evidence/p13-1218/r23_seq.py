#!/usr/bin/env python3
"""ROUND 23 attempt 4: sequential reference and application phases."""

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
from transformers import AutoTokenizer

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


def vram_free():
    total = int(Path("/sys/class/drm/card0/device/mem_info_vram_total").read_text())
    used = int(Path("/sys/class/drm/card0/device/mem_info_vram_used").read_text())
    return total - used


def prompt_ids(model_src):
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    tok = AutoTokenizer.from_pretrained(model_src)
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError("prompt length is not 978: %d" % len(ids))  # noqa: UP031
    return text, ids


def ref_request(server_url, ids, tag):
    body = json.dumps(
        {
            "prompt": ids,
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
        raise RuntimeError("reference prompt_ms missing")
    B(
        "L23S-REF-REP",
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
    return float(timings["prompt_ms"]) / 1000.0


def phase_r(model_src, server_url):
    _text, ids = prompt_ids(model_src)
    B("L23S-R-ENV", f"reference={server_url} prompt_tokens=978 reps=10 warmups=2")
    for warm in range(2):
        ref_request(server_url, ids, "warm%d" % warm)  # noqa: UP031
    walls = [ref_request(server_url, ids, "rep%d" % rep) for rep in range(10)]  # noqa: UP031
    B(
        "L23S-R-STEADY",
        f"n=10 median_ms={statistics.median(walls) * 1000:.3f} spread_ms={(max(walls) - min(walls)) * 1000:.3f}",
    )
    B("L23S-R-DONE", "run_rc=0")


def our_rep(model, tok, ids, rep):
    before = snapshot()
    active_before = mx.get_active_memory()
    t0 = time.perf_counter()
    tokens = R.identity_run(model, tok, ids, 1)
    wall = time.perf_counter() - t0
    after = snapshot()
    active_after = mx.get_active_memory()
    B(
        "L23S-OUR-REP",
        "rep=%d cold=%s wall_ms=%.3f hits=%d inserts=%d evictions=%d cache_peak=%d cap=%d effective_cap=%d active_before_bytes=%d active_after_bytes=%d stream_sha=%s"  # noqa: UP031
        % (
            rep,
            rep == 0,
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
    return {
        "rep": rep,
        "wall": wall,
        "hits": after["hits"] - before["hits"],
        "inserts": after["inserts"] - before["inserts"],
        "evictions": after["evictions"] - before["evictions"],
        "cache_peak": after["cache_peak"],
        "cap": after["cap"],
        "effective_cap": after["effective_cap"],
    }


def phase_o(model_src):
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    os.environ.pop("MLX_ROCM_LAST_POS_DEBUG", None)
    os.environ.pop("MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES", None)
    B("L23S-O-FREE-BEFORE", "free_bytes=%d" % vram_free())  # noqa: UP031
    model, tok, _ = R.load_engine(model_src)
    try:
        mlx_v = _md.version("mlx")
    except Exception:  # noqa: BLE001
        mlx_v = "n/a"
    try:
        lm_v = _md.version("mlx-lm")
    except Exception:  # noqa: BLE001
        lm_v = "n/a"
    _text, ids = prompt_ids(model_src)
    B(
        "L23S-O-ENV",
        f"venv={sys.prefix} so_md5={md5_file(so_path())} wheel={mlx_v} mlx-lm={lm_v} model={model_src} overrides=none",
    )
    records = []
    died = []
    for rep in range(10):
        try:
            records.append(our_rep(model, tok, ids, rep))
        except Exception as exc:  # noqa: BLE001
            died.append(rep)
            B(
                "L23S-OUR-DIED",
                "rep=%d error=%s" % (rep, str(exc).replace("\n", " ")[:300]),  # noqa: UP031
            )
    # Rep 0 is the cold rep; exclude it by its recorded index.
    steady = [r for r in records if r["rep"] != 0]
    if steady:
        walls = [r["wall"] for r in steady]
        B(
            "L23S-O-STEADY",
            "n=%d median_ms=%.3f spread_ms=%.3f"  # noqa: UP031
            % (
                len(walls),
                statistics.median(walls) * 1000,
                (max(walls) - min(walls)) * 1000,
            ),
        )
    else:
        B("L23S-O-STEADY", "n=0 median_ms=0 spread_ms=0")
    B(
        "L23S-O-CACHE",
        "hits=%s inserts=%s evictions=%s final_cache_peak=%d final_cap=%d final_effective_cap=%d died=%s"  # noqa: UP031
        % (
            [r["hits"] for r in records],
            [r["inserts"] for r in records],
            [r["evictions"] for r in records],
            records[-1]["cache_peak"] if records else 0,
            records[-1]["cap"] if records else 0,
            records[-1]["effective_cap"] if records else 0,
            died,
        ),
    )
    gate_tokens = R.identity_run(model, tok, ids, 8)
    pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
    expected = pin["tokens"][: len(gate_tokens)]
    gate_match = gate_tokens == expected
    B(
        "L23S-O-OUTPUT-GATE",
        "generated_ids=%s count=%d pin_ids=%s match=%s"  # noqa: UP031
        % (gate_tokens, len(gate_tokens), expected, gate_match),
    )
    if not gate_match:
        B("L23S-O-GATE-FAIL", "full-sequence gate mismatch")
    run_rc = 1 if died or not gate_match else 0
    B("L23S-O-DONE", "run_rc=%d died=%s gate_match=%s" % (run_rc, died, gate_match))  # noqa: UP031
    sys.exit(run_rc)


def main():
    phase = sys.argv[1]
    model_src = sys.argv[2]
    if phase == "R":
        phase_r(model_src, sys.argv[3])
    elif phase == "O":
        phase_o(model_src)
    else:
        raise RuntimeError(f"unknown phase {phase}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        B(
            "L23S-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        sys.exit(1)
