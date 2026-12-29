#!/usr/bin/env python3
"""ROUND 25: one real Phi3 depth arm per process, five timed reps."""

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
from mlx.utils import tree_flatten

N_REPS = 5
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


def vram_stats():
    total = int(Path("/sys/class/drm/card0/device/mem_info_vram_total").read_text())
    used = int(Path("/sys/class/drm/card0/device/mem_info_vram_used").read_text())
    return {"total_bytes": total, "used_bytes": used, "free_bytes": total - used}


def parameter_count(model):
    return sum(int(x.size) for _name, x in tree_flatten(model.parameters()))


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r25_probe.py L MODEL_SRC OUT_DIR")
    requested_l = int(sys.argv[1])
    if requested_l not in {32, 16, 8, 1}:
        raise SystemExit("unsupported L %d" % requested_l)  # noqa: UP031
    model_src, out_dir = sys.argv[2:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    free_before = vram_stats()
    B(
        "R25-FREE",
        "phase=before_load total=%d used=%d free=%d"  # noqa: UP031
        % (
            free_before["total_bytes"],
            free_before["used_bytes"],
            free_before["free_bytes"],
        ),
    )
    model, tok, _md = R.load_engine(model_src)
    if len(model.model.layers) < requested_l:
        raise RuntimeError("loaded model has fewer than %d layers" % requested_l)  # noqa: UP031
    model.model.layers = model.model.layers[:requested_l]
    model.model.num_hidden_layers = requested_l
    object.__setattr__(model.args, "num_hidden_layers", requested_l)
    readback_layers = len(model.layers)
    loaded_config_layers = model.model.num_hidden_layers
    params = parameter_count(model)
    if readback_layers != requested_l or loaded_config_layers != requested_l:
        raise RuntimeError(
            "loaded layer readback mismatch: requested=%d list=%d config=%d"  # noqa: UP031
            % (requested_l, readback_layers, loaded_config_layers)
        )
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError("prompt length is not 978: %d" % len(ids))  # noqa: UP031
    prompt_sha = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    B(
        "R25-ENV",
        "L=%d readback_layers=%d loaded_config_layers=%d parameter_count=%d prompt_tokens=978 reps=%d model=%s"  # noqa: UP031
        % (
            requested_l,
            readback_layers,
            loaded_config_layers,
            params,
            N_REPS,
            model_src,
        ),
    )
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        t0 = time.perf_counter()
        tokens = R.identity_run(model, tok, ids, 1)
        wall = time.perf_counter() - t0
        after = snapshot()
        active_after = mx.get_active_memory()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "wall_ms": wall * 1000,
            "hits": after["hits"] - before["hits"],
            "inserts": after["inserts"] - before["inserts"],
            "evictions": after["evictions"] - before["evictions"],
            "cache_peak": after["cache_peak"],
            "cap": after["cap"],
            "effective_cap": after["effective_cap"],
            "active_before_bytes": active_before,
            "active_after_bytes": active_after,
            "stream_sha": sha_stream(tokens),
        }
        records.append(record)
        B(
            "R25-REP",
            "L=%d rep=%d cold=%s wall_ms=%.3f hits=%d inserts=%d evictions=%d cache_peak=%d cap=%d effective_cap=%d active_before_bytes=%d active_after_bytes=%d stream_sha=%s"  # noqa: UP031
            % (
                requested_l,
                rep,
                rep == 0,
                record["wall_ms"],
                record["hits"],
                record["inserts"],
                record["evictions"],
                record["cache_peak"],
                record["cap"],
                record["effective_cap"],
                active_before,
                active_after,
                record["stream_sha"],
            ),
        )
    walls = [r["wall_ms"] for r in records]
    steady_walls = walls[1:]
    evictions = [r["evictions"] for r in records]
    stream_stable = len({r["stream_sha"] for r in records}) == 1
    gate_match = None
    if requested_l == 32:
        gate_tokens = R.identity_run(model, tok, ids, 8)
        pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
        expected = pin["tokens"][: len(gate_tokens)]
        gate_match = gate_tokens == expected
        B(
            "R25-OUTPUT-GATE",
            f"L=32 generated_ids={gate_tokens} pin_ids={expected} match={gate_match}",
        )
    free_after = vram_stats()
    B(
        "R25-FREE",
        "phase=after_reps total=%d used=%d free=%d"  # noqa: UP031
        % (
            free_after["total_bytes"],
            free_after["used_bytes"],
            free_after["free_bytes"],
        ),
    )
    structure_valid = (
        readback_layers == requested_l
        and loaded_config_layers == requested_l
        and params > 0
        and stream_stable
        and not any(evictions)
        and (requested_l != 32 or gate_match is True)
    )
    payload = {
        "L": requested_l,
        "readback_layer_count": readback_layers,
        "loaded_config_layer_count": loaded_config_layers,
        "parameter_count": params,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha,
        "reps": records,
        "median_ms": statistics.median(walls),
        "spread_ms": max(walls) - min(walls),
        "walls_ms": walls,
        "steady": {
            "n": len(steady_walls),
            "median_ms": statistics.median(steady_walls),
            "spread_ms": max(steady_walls) - min(steady_walls),
            "walls_ms": steady_walls,
        },
        "evictions": evictions,
        "churned": any(evictions),
        "stream_stable": stream_stable,
        "gate_match": gate_match,
        "structure_valid": structure_valid,
        "free_before": free_before,
        "free_after": free_after,
        "final_cache": {
            "cache_peak": records[-1]["cache_peak"],
            "cap": records[-1]["cap"],
            "effective_cap": records[-1]["effective_cap"],
        },
    }
    (out / ("L%d.json" % requested_l)).write_text(json.dumps(payload, indent=2) + "\n")  # noqa: UP031
    run_rc = 0 if structure_valid else 2
    B(
        "R25-DONE",
        "L=%d run_rc=%d structure_valid=%s median_ms=%.3f spread_ms=%.3f"  # noqa: UP031
        % (
            requested_l,
            run_rc,
            structure_valid,
            payload["median_ms"],
            payload["spread_ms"],
        ),
    )
    return run_rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R25-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        sys.exit(1)
