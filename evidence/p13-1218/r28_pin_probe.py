#!/usr/bin/env python3
"""ROUND 28: one phi4-mini application arm per process."""

import ctypes
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

EXPECTED_SO_MD5 = "7f741814096164ab1883328c11882965"
COUNTER_OFFSETS = {
    "hits": 0x7D769F8,
    "inserts": 0x7D76A10,
    "evictions": 0x7D76A28,
    "cache_peak": 0x7D76A50,
    "cap": 0x7D76A58,
    "effective_cap": 0x7D76B98,
}
CURRENT_ARM = "unknown"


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


def main():
    global CURRENT_ARM
    if len(sys.argv) != 4:
        raise SystemExit("usage: r28_pin_probe.py MODEL_SRC ARM OUT_DIR")
    model_src, arm, out_dir = sys.argv[1:]
    if arm not in {"A", "B", "C"}:
        raise RuntimeError(f"unsupported arm {arm}")
    CURRENT_ARM = arm
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    model, tok, model_dir = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError("prompt length is not 978: %d" % len(ids))  # noqa: UP031
    weight_file_bytes = sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )
    B(
        "R28-ENV",
        "arm=%s model=%s resolved_model=%s wheel_so_md5=%s prompt_tokens=%d weight_file_bytes=%d pin_env=%s reps=10 cold_excluded=1"  # noqa: UP031
        % (
            arm,
            model_src,
            model_dir,
            wheel_md5,
            len(ids),
            weight_file_bytes,
            os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        ),
    )
    records = []
    for rep in range(10):
        before = snapshot()
        active_before = mx.get_active_memory()
        t0 = time.perf_counter()
        record = {"rep": rep, "cold": rep == 0}
        try:
            tokens = R.identity_run(model, tok, ids, 1)
            wall_ms = (time.perf_counter() - t0) * 1000
            after = snapshot()
            record.update(
                wall_ms=wall_ms,
                hits=after["hits"] - before["hits"],
                inserts=after["inserts"] - before["inserts"],
                evictions=after["evictions"] - before["evictions"],
                cache_peak=after["cache_peak"],
                cap=after["cap"],
                effective_cap=after["effective_cap"],
                active_before_bytes=active_before,
                active_after_bytes=mx.get_active_memory(),
                generated_token_ids=tokens,
                stream_sha=sha_stream(tokens),
            )
        except Exception as exc:  # noqa: BLE001
            record.update(
                wall_ms=(time.perf_counter() - t0) * 1000,
                evictions=snapshot()["evictions"] - before["evictions"],
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        records.append(record)
        B(
            "R28-REP",
            "arm=%s rep=%d cold=%s wall_ms=%.6f evictions=%s stream_sha=%s error=%s"  # noqa: UP031
            % (
                arm,
                rep,
                rep == 0,
                record.get("wall_ms"),
                record.get("evictions"),
                record.get("stream_sha"),
                record.get("error", "none"),
            ),
        )
    steady_records = [r for r in records if not r["cold"] and "error" not in r]
    walls = [r["wall_ms"] for r in steady_records]
    steady = {
        "n": len(walls),
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "walls_ms": walls,
    }
    output_gate = {}
    try:
        tokens = R.identity_run(model, tok, ids, 8)
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
        logits = model(mx.array([ids], dtype=mx.int32))
        last = logits[:, -1, :]
        mx.eval(last)
        arr = np.array(last)
        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        shape = tuple(last.shape)
        output_gate = {
            "generated_token_ids": tokens,
            "count": len(tokens),
            "stream_sha": sha_stream(tokens),
            "logits_sha256": digest,
            "last_logits_shape": shape,
        }
        B(
            "R28-OUTPUT",
            "arm=%s generated_token_ids=%s count=%d stream_sha=%s logits_sha256=%s last_logits_shape=%s"  # noqa: UP031
            % (arm, tokens, len(tokens), sha_stream(tokens), digest, shape),
        )
    except Exception as exc:  # noqa: BLE001
        output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        B("R28-OUTPUT-ERROR", "arm={} {}".format(arm, output_gate["error"]))
    finally:
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    evictions = [r.get("evictions", 0) for r in records]
    valid = (
        len(records) == 10
        and steady["n"] == 9
        and not any(evictions)
        and output_gate.get("count") == 8
        and not any("error" in r for r in records)
    )
    payload = {
        "arm": arm,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "prompt_tokens": len(ids),
        "weight_file_bytes": weight_file_bytes,
        "pin_env": os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default"),
        "reps": records,
        "steady": steady,
        "evictions": evictions,
        "output_gate": output_gate,
        "valid": valid,
    }
    (out / (f"arm_{arm}.json")).write_text(json.dumps(payload, indent=2) + "\n")
    B(
        "R28-DONE",
        "arm=%s run_rc=%d valid=%s steady_n=%d median_ms=%s spread_ms=%s evictions=%s"  # noqa: UP031
        % (
            arm,
            0 if valid else 2,
            valid,
            steady["n"],
            steady["median_ms"],
            steady["spread_ms"],
            evictions,
        ),
    )
    return 0 if valid else 2


if __name__ == "__main__":
    arm = sys.argv[2] if len(sys.argv) > 2 else "unknown"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R28-ERROR",
            "arm={} {}: {}".format(
                arm, type(exc).__name__, str(exc).replace("\n", " ")[:500]
            ),
        )
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / (f"arm_{arm}.json")).write_text(
            json.dumps(
                {
                    "arm": arm,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
