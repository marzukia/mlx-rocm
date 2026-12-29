#!/usr/bin/env python3
"""ROUND 29: one full-depth prompt-length arm per process."""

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
N_REPS = 5
ALLOWED_T = {978, 489, 244, 122}
COUNTER_OFFSETS = {
    "hits": 0x7D769F8,
    "inserts": 0x7D76A10,
    "evictions": 0x7D76A28,
    "cache_peak": 0x7D76A50,
    "cap": 0x7D76A58,
    "effective_cap": 0x7D76B98,
}
CURRENT_T = 0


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


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def weight_file_bytes(model_dir):
    return sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )


def main():
    global CURRENT_T
    if len(sys.argv) != 4:
        raise SystemExit("usage: r29_probe.py T MODEL_SRC OUT_DIR")
    requested_t = int(sys.argv[1])
    if requested_t not in ALLOWED_T:
        raise SystemExit("unsupported T %d" % requested_t)  # noqa: UP031
    CURRENT_T = requested_t
    model_src, out_dir = sys.argv[2:]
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
    readback_layers = len(model.layers)
    loaded_config_layers = model.model.num_hidden_layers
    if readback_layers != 32 or loaded_config_layers != 32:
        raise RuntimeError(
            "full-depth readback mismatch: list=%d config=%d"  # noqa: UP031
            % (readback_layers, loaded_config_layers)
        )
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978: %d" % len(full_ids))  # noqa: UP031
    ids = full_ids[:requested_t]
    if len(ids) != requested_t:
        raise RuntimeError("arm prompt length mismatch")
    weights = weight_file_bytes(model_dir)
    pin_env = os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default")
    B(
        "R29-ENV",
        "T=%d readback_layers=%d loaded_config_layers=%d prompt_tokens=%d prompt_sha256=%s full_prompt_sha256=%s prompt_form=open-cut-prefix model=%s resolved_model=%s wheel_so_md5=%s weight_file_bytes=%d active_loaded_bytes=%d pin_env=%s reps=%d cold_excluded=1"  # noqa: UP031
        % (
            requested_t,
            readback_layers,
            loaded_config_layers,
            len(ids),
            prompt_sha(ids),
            prompt_sha(full_ids),
            model_src,
            model_dir,
            wheel_md5,
            weights,
            mx.get_active_memory(),
            pin_env,
            N_REPS,
        ),
    )
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        record = {"rep": rep, "cold": rep == 0}
        t0 = time.perf_counter()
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
                peak_after_bytes=mx.get_peak_memory(),
                cache_after_bytes=mx.get_cache_memory(),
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
            "R29-REP",
            "T=%d rep=%d cold=%s wall_ms=%.6f evictions=%s active_before_bytes=%s active_after_bytes=%s peak_after_bytes=%s cache_after_bytes=%s stream_sha=%s error=%s"  # noqa: UP031
            % (
                requested_t,
                rep,
                rep == 0,
                record.get("wall_ms"),
                record.get("evictions", 0),
                record.get("active_before_bytes"),
                record.get("active_after_bytes"),
                record.get("peak_after_bytes"),
                record.get("cache_after_bytes"),
                record.get("stream_sha"),
                record.get("error", "none"),
            ),
        )
    steady_records = [r for r in records if not r["cold"] and "error" not in r]
    walls = [r["wall_ms"] for r in steady_records]
    successful = [r for r in records if "error" not in r]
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
    output_gate = {}
    if requested_t == 978:
        try:
            gate_tokens = R.identity_run(model, tok, ids, 8)
            pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
            expected = pin["tokens"][: len(gate_tokens)]
            output_gate = {
                "generated_token_ids": gate_tokens,
                "count": len(gate_tokens),
                "stream_sha": sha_stream(gate_tokens),
                "match": gate_tokens == expected,
            }
            B(
                "R29-OUTPUT-GATE",
                "T=978 generated_ids={} pin_ids={} match={}".format(
                    gate_tokens, expected, output_gate["match"]
                ),
            )
        except Exception as exc:  # noqa: BLE001
            output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            B("R29-OUTPUT-ERROR", "T=978 {}".format(output_gate["error"]))
    steady = {
        "n": len(walls),
        "median_ms": statistics.median(walls) if walls else None,
        "spread_ms": max(walls) - min(walls) if walls else None,
        "walls_ms": walls,
    }
    valid = (
        len(records) == N_REPS
        and len(walls) == N_REPS - 1
        and not any("error" in r for r in records)
        and stream_stable
        and counter_layout_valid
        and not any(evictions)
        and pin_env == "default"
        and (requested_t != 978 or output_gate.get("match") is True)
    )
    payload = {
        "T": requested_t,
        "readback_layer_count": readback_layers,
        "loaded_config_layer_count": loaded_config_layers,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "full_prompt_sha256": prompt_sha(full_ids),
        "prompt_form": "open-cut-prefix",
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weights,
        "pin_env": pin_env,
        "reps": records,
        "steady": steady,
        "evictions": evictions,
        "churned": any(evictions),
        "stream_stable": stream_stable,
        "counter_layout_valid": counter_layout_valid,
        "output_gate": output_gate,
        "valid": valid,
    }
    (out / ("T%d.json" % requested_t)).write_text(json.dumps(payload, indent=2) + "\n")  # noqa: UP031
    run_rc = 0 if valid else 2
    B(
        "R29-DONE",
        "T=%d run_rc=%d valid=%s steady_n=%d median_ms=%s spread_ms=%s evictions=%s"  # noqa: UP031
        % (
            requested_t,
            run_rc,
            valid,
            len(walls),
            steady["median_ms"],
            steady["spread_ms"],
            evictions,
        ),
    )
    return run_rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R29-ERROR",
            "T={} {}: {}".format(
                sys.argv[1] if len(sys.argv) > 1 else "unknown",
                type(exc).__name__,
                str(exc).replace("\n", " ")[:500],
            ),
        )
        out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        label = sys.argv[1] if len(sys.argv) > 1 else "unknown"
        (out_dir / (f"T{label}.json")).write_text(
            json.dumps(
                {
                    "T": label,
                    "valid": False,
                    "status": "ERROR",
                    "error": str(exc).replace("\n", " ")[:500],
                },
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
