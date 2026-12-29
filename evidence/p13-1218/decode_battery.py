#!/usr/bin/env python3
"""Seven-face decode battery: ten paired prefill/full-generation reps per face."""

import ctypes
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

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
N_REPS = 10
GEN_TOKENS = 512
DECODE_TOKENS = GEN_TOKENS - 1
CHURN_STATE_LABEL = os.environ.get("DB_CHURN_STATE_LABEL") == "1"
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
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


BASE = so_base()


def snapshot():
    return {
        name: ctypes.c_uint64.from_address(BASE + offset).value
        for name, offset in COUNTER_OFFSETS.items()
    }


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def weight_file_bytes(model_dir):
    return sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: decode_battery.py FACE MODEL_SRC OUT_DIR")
    face, model_src, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    pin_env = os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default")
    if pin_env != "default":
        raise RuntimeError("decode battery requires default pin")
    B("DECODE-FACE-START", f"face={face}")
    model, tok, model_dir = R.load_engine(model_src)
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    weights = weight_file_bytes(model_dir)
    B(
        "DECODE-ENV",
        "face=%s model=%s resolved_model=%s wheel_so_md5=%s prompt_tokens=%d gen_tokens=%d reps=%d cold_excluded=1 weight_file_bytes=%d active_loaded_bytes=%d pin_env=%s"  # noqa: UP031
        % (
            face,
            model_src,
            model_dir,
            wheel_md5,
            len(ids),
            GEN_TOKENS,
            N_REPS,
            weights,
            mx.get_active_memory(),
            pin_env,
        ),
    )
    R.identity_run(model, tok, ids, 8)
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        record = {"rep": rep, "cold": rep == 0, "active_before_bytes": active_before}
        try:
            t0 = time.perf_counter()
            R.identity_run(model, tok, ids, 1)
            pre_wall = time.perf_counter() - t0
            t0 = time.perf_counter()
            tokens = R.identity_run(model, tok, ids, GEN_TOKENS)
            full_wall = time.perf_counter() - t0
            after = snapshot()
            decode_wall = full_wall - pre_wall
            record.update(
                prefill_wall_ms=pre_wall * 1000,
                full_wall_ms=full_wall * 1000,
                decode_wall_ms=decode_wall * 1000,
                prefill_tok_s=len(ids) / pre_wall if pre_wall > 0 else None,
                decode_tok_s=DECODE_TOKENS / decode_wall if decode_wall > 0 else None,
                hits=after["hits"] - before["hits"],
                inserts=after["inserts"] - before["inserts"],
                evictions=after["evictions"] - before["evictions"],
                cache_peak=after["cache_peak"],
                cap=after["cap"],
                effective_cap=after["effective_cap"],
                active_after_bytes=mx.get_active_memory(),
                peak_after_bytes=mx.get_peak_memory(),
                cache_after_bytes=mx.get_cache_memory(),
                generated_token_ids=tokens,
                stream_sha=sha_stream(tokens),
            )
        except Exception as exc:  # noqa: BLE001
            after = snapshot()
            record.update(
                prefill_wall_ms=record.get("prefill_wall_ms"),
                full_wall_ms=record.get("full_wall_ms"),
                decode_wall_ms=record.get("decode_wall_ms"),
                evictions=after["evictions"] - before["evictions"],
                active_after_bytes=mx.get_active_memory(),
                peak_after_bytes=mx.get_peak_memory(),
                cache_after_bytes=mx.get_cache_memory(),
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        records.append(record)
        B(
            "DECODE-REP",
            "face=%s rep=%d cold=%s prefill_wall_ms=%s full_wall_ms=%s decode_wall_ms=%s decode_tok_s=%s evictions=%s active_before_bytes=%s active_after_bytes=%s peak_after_bytes=%s cache_after_bytes=%s stream_sha=%s error=%s"  # noqa: UP031
            % (
                face,
                rep,
                rep == 0,
                record.get("prefill_wall_ms"),
                record.get("full_wall_ms"),
                record.get("decode_wall_ms"),
                record.get("decode_tok_s"),
                record.get("evictions", 0),
                active_before,
                record.get("active_after_bytes"),
                record.get("peak_after_bytes"),
                record.get("cache_after_bytes"),
                record.get("stream_sha"),
                record.get("error", "none"),
            ),
        )
    successful = [r for r in records if "error" not in r]
    steady = [r for r in successful if not r["cold"]]
    decode_walls = [
        r["decode_wall_ms"] for r in steady if r.get("decode_wall_ms") is not None
    ]
    decode_rates = [
        r["decode_tok_s"] for r in steady if r.get("decode_tok_s") is not None
    ]
    prefill_rates = [
        r["prefill_tok_s"] for r in steady if r.get("prefill_tok_s") is not None
    ]
    evictions = [r.get("evictions", 0) for r in records]
    stream_stable = (
        bool(successful) and len({r.get("stream_sha") for r in successful}) == 1
    )
    counter_layout_valid = bool(successful) and all(
        all(
            key in r
            for key in (
                "hits",
                "inserts",
                "evictions",
                "cache_peak",
                "cap",
                "effective_cap",
                "active_after_bytes",
                "peak_after_bytes",
                "cache_after_bytes",
            )
        )
        for r in successful
    )
    churned = any(evictions)
    complete = len(records) == N_REPS
    valid = (
        complete
        and stream_stable
        and counter_layout_valid
        and bool(steady)
        and (not churned or CHURN_STATE_LABEL)
    )
    steady_result = {
        "n": len(steady),
        "decode_median_ms": statistics.median(decode_walls) if decode_walls else None,
        "decode_spread_ms": (
            max(decode_walls) - min(decode_walls) if decode_walls else None
        ),
        "decode_median_tok_s": (
            statistics.median(decode_rates) if decode_rates else None
        ),
        "decode_spread_tok_s": (
            max(decode_rates) - min(decode_rates) if decode_rates else None
        ),
        "prefill_median_tok_s": (
            statistics.median(prefill_rates) if prefill_rates else None
        ),
        "prefill_spread_tok_s": (
            max(prefill_rates) - min(prefill_rates) if prefill_rates else None
        ),
        "decode_walls_ms": decode_walls,
        "decode_rates_tok_s": decode_rates,
    }
    payload = {
        "face": face,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "prompt_tokens": len(ids),
        "gen_tokens": GEN_TOKENS,
        "decode_tokens": DECODE_TOKENS,
        "pin_env": pin_env,
        "weight_file_bytes": weights,
        "reps": records,
        "steady": steady_result,
        "evictions": evictions,
        "churned": churned,
        "churn_state_label": CHURN_STATE_LABEL,
        "stream_stable": stream_stable,
        "counter_layout_valid": counter_layout_valid,
        "complete": complete,
        "malloc_deaths": [r["error"] for r in records if "error" in r],
        "valid": valid,
    }
    (out / (face + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "DECODE-STEADY",
        "face=%s n=%d decode_median_tok_s=%s decode_spread_tok_s=%s decode_median_ms=%s decode_spread_ms=%s evictions=%s stream_stable=%s valid=%s malloc_deaths=%d"  # noqa: UP031
        % (
            face,
            len(steady),
            steady_result["decode_median_tok_s"],
            steady_result["decode_spread_tok_s"],
            steady_result["decode_median_ms"],
            steady_result["decode_spread_ms"],
            evictions,
            stream_stable,
            valid,
            len(payload["malloc_deaths"]),
        ),
    )
    B(
        "DECODE-FACE-DONE",
        "face=%s run_rc=%d valid=%s" % (face, 0 if valid else 2, valid),  # noqa: UP031
    )
    return 0 if valid else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        face = sys.argv[1] if len(sys.argv) > 1 else "unknown"
        B(
            "DECODE-ERROR",
            "face={} {}: {}".format(
                face, type(exc).__name__, str(exc).replace("\n", " ")[:500]
            ),
        )
        out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        (out / (face + ".json")).write_text(
            json.dumps(
                {
                    "face": face,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
