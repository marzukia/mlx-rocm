#!/usr/bin/env python3
"""ROUND 29a2: one warm process with three rotated scaling rounds."""

import ctypes
import hashlib
import json
import os
import signal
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
PER_ARM_BOUND = 60
SESSION_BOUND = 180
ROUNDS = (
    (1, (978, 244, 489, 122)),
    (2, (244, 122, 978, 489)),
    (3, (489, 978, 122, 244)),
)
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


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def weight_file_bytes(model_dir):
    return sum(
        p.stat().st_size for p in Path(model_dir).rglob("*.safetensors") if p.is_file()
    )


def arm_timeout(_signum, _frame):
    raise TimeoutError("per-arm bound 60 s")


def run_rep(model, tok, full_ids, t, round_index, rep_index, discarded=False):
    ids = full_ids[:t]
    before = snapshot()
    active_before = mx.get_active_memory()
    record = {
        "T": t,
        "round": round_index,
        "rep": rep_index,
        "discarded": discarded,
        "active_before_bytes": active_before,
    }
    t0 = time.perf_counter()
    signal.signal(signal.SIGALRM, arm_timeout)
    signal.setitimer(signal.ITIMER_REAL, PER_ARM_BOUND)
    try:
        tokens = R.identity_run(model, tok, ids, 1)
        record.update(
            wall_ms=(time.perf_counter() - t0) * 1000,
            hits=snapshot()["hits"] - before["hits"],
            inserts=snapshot()["inserts"] - before["inserts"],
            evictions=snapshot()["evictions"] - before["evictions"],
            cache_peak=snapshot()["cache_peak"],
            cap=snapshot()["cap"],
            effective_cap=snapshot()["effective_cap"],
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
            active_after_bytes=mx.get_active_memory(),
            peak_after_bytes=mx.get_peak_memory(),
            cache_after_bytes=mx.get_cache_memory(),
            error=f"{type(exc).__name__}: {str(exc)[:300]}",
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    B(
        "R29A2-REP",
        "T=%d round=%d rep=%d discarded=%s wall_ms=%.6f evictions=%s active_before_bytes=%s active_after_bytes=%s peak_after_bytes=%s cache_after_bytes=%s stream_sha=%s error=%s"  # noqa: UP031
        % (
            t,
            round_index,
            rep_index,
            discarded,
            record.get("wall_ms"),
            record.get("evictions", 0),
            active_before,
            record.get("active_after_bytes"),
            record.get("peak_after_bytes"),
            record.get("cache_after_bytes"),
            record.get("stream_sha"),
            record.get("error", "none"),
        ),
    )
    return record


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r29a2_probe.py MODEL_SRC OUT_DIR")
    model_src, out_dir = sys.argv[1:]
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
        raise RuntimeError("round 29a2 requires default pin")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("round 29a2 requires full 32-layer depth")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    if len(full_ids) != 978:
        raise RuntimeError("full prompt length is not 978")
    weights = weight_file_bytes(model_dir)
    B(
        "R29A2-ENV",
        "model=%s resolved_model=%s wheel_so_md5=%s weight_file_bytes=%d prompt_tokens=978 full_prompt_sha256=%s pin_env=%s warmup=3 discarded rounds=3 per_arm_bound=%d session_bound=%d state_label=cache-warm"  # noqa: UP031
        % (
            model_src,
            model_dir,
            wheel_md5,
            weights,
            prompt_sha(full_ids),
            pin_env,
            PER_ARM_BOUND,
            SESSION_BOUND,
        ),
    )
    start = time.monotonic()
    warmup = []
    for rep in range(3):
        warmup.append(run_rep(model, tok, full_ids, 978, 0, rep, discarded=True))
    (out / "warmup.json").write_text(json.dumps(warmup, indent=2) + "\n")
    rounds = []
    stopped = False
    for round_index, order in ROUNDS:
        if stopped:
            break
        entry = {"round": round_index, "order": list(order), "arms": []}
        for t in order:
            if time.monotonic() - start >= SESSION_BOUND - 20:
                B(
                    "R29A2-SESSION-STOP",
                    "T=%d round=%d reason=session_bound" % (t, round_index),  # noqa: UP031
                )
                stopped = True
                break
            counters = snapshot()
            B(
                "R29A2-ARM-START",
                "T=%d round=%d active_bytes=%d peak_bytes=%d cache_bytes=%d cap=%d effective_cap=%d"  # noqa: UP031
                % (
                    t,
                    round_index,
                    mx.get_active_memory(),
                    mx.get_peak_memory(),
                    mx.get_cache_memory(),
                    counters["cap"],
                    counters["effective_cap"],
                ),
            )
            record = run_rep(model, tok, full_ids, t, round_index, round_index - 1)
            entry["arms"].append(record)
            (out / ("round%d_T%d.json" % (round_index, t))).write_text(  # noqa: UP031
                json.dumps(record, indent=2) + "\n"
            )
        rounds.append(entry)
        (out / ("round%d.json" % round_index)).write_text(  # noqa: UP031
            json.dumps(entry, indent=2) + "\n"
        )
    output_gate = {}
    if time.monotonic() - start < SESSION_BOUND - 10:
        try:
            gate_tokens = R.identity_run(model, tok, full_ids, 8)
            pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
            expected = pin["tokens"][: len(gate_tokens)]
            output_gate = {
                "generated_token_ids": gate_tokens,
                "count": len(gate_tokens),
                "stream_sha": sha_stream(gate_tokens),
                "match": gate_tokens == expected,
            }
            B(
                "R29A2-OUTPUT-GATE",
                "generated_ids={} pin_ids={} match={}".format(
                    gate_tokens, expected, output_gate["match"]
                ),
            )
        except Exception as exc:  # noqa: BLE001
            output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    else:
        output_gate = {"skipped": "session bound"}
    complete = (
        not stopped
        and len(rounds) == 3
        and all(len(entry["arms"]) == 4 for entry in rounds)
        and not any("error" in rec for entry in rounds for rec in entry["arms"])
    )
    payload = {
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "wheel_so_md5": wheel_md5,
        "weight_file_bytes": weights,
        "full_prompt_sha256": prompt_sha(full_ids),
        "pin_env": pin_env,
        "state_label": "cache-warm",
        "warmup": warmup,
        "rounds": rounds,
        "output_gate": output_gate,
        "complete": complete,
        "session_stopped": stopped,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2) + "\n")
    B("R29A2-DONE", f"complete={complete} session_stopped={stopped}")
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        B(
            "R29A2-ERROR",
            "{}: {}".format(type(exc).__name__, str(exc).replace("\n", " ")[:500]),
        )
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe-error.json").write_text(
            json.dumps(
                {"status": "ERROR", "error": str(exc).replace("\n", " ")[:500]},
                indent=2,
            )
            + "\n"
        )
        sys.exit(1)
