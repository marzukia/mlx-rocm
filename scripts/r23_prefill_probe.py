#!/usr/bin/env python3
"""R23 same-session prefill dispatch ruler; no device sync is added."""

import ctypes
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ["R23_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import itertools

import mlx.core as mx
import run as R

CONTROL_REPS = 3
INSTRUMENTED_REPS = 3
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
CONTROL_BAND_MIN_MS = 145.88399301283062
CONTROL_BAND_MAX_MS = 147.79853983782232
EXPECTED_LAUNCH_MIN = 1887
EXPECTED_LAUNCH_MAX = 1894
REFERENCE_LAUNCHES = 1155
POOL_CEILING_MS = 13.567605247713672


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def phase(tag, message):
    print(f"R23-{tag} {message}", flush=True)


def load_r23_lib():
    lib = ctypes.CDLL(str(so_path()))
    for name in ("mlx_r23_reset", "mlx_r23_start", "mlx_r23_stop"):
        getattr(lib, name).argtypes = []
    lib.mlx_r23_dump.argtypes = [ctypes.c_char_p]
    lib.mlx_r23_dump.restype = None
    return lib


def read_dump(path):
    metadata = {}
    eval_stamps = []
    launch_stamps = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("R23_DUMP "):
            for item in line.split()[1:]:
                key, value = item.split("=", 1)
                metadata[key] = int(value)
        elif line.startswith("E "):
            eval_stamps.append(int(line.split()[1]))
        elif line.startswith("L "):
            launch_stamps.append(int(line.split()[1]))
    return metadata, eval_stamps, launch_stamps


def interval_values(stamps):
    ordered = sorted(stamps)
    return [b - a for a, b in itertools.pairwise(ordered)]


def interval_stats(intervals):
    if not intervals:
        return {"count": 0}
    ordered = sorted(intervals)
    median = statistics.median(ordered)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": len(intervals),
        "median_ns": median,
        "p95_ns": ordered[p95_index],
        "max_ns": max(ordered),
        "median_us": median / 1000,
        "p95_us": ordered[p95_index] / 1000,
        "max_us": max(ordered) / 1000,
    }


def public_rep(record):
    return {
        key: value for key, value in record.items() if not key.endswith("_intervals")
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r23_prefill_probe.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R23_EXPECTED_SO_MD5"]
    actual_md5 = md5_file(so_path())
    if actual_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {actual_md5} != {expected_md5}")
    lib = load_r23_lib()
    lib.mlx_r23_reset()
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    phase("PHASE-START", "phase=model_load")
    model, tok, _model_dir = R.load_engine(model_src)
    phase("PHASE-DONE", "phase=model_load")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != 978:
        raise RuntimeError(f"prompt length mismatch: {len(ids)}")
    prompt_hash = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    repo_head = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    phase(
        "ENV",
        f"wheel_md5={actual_md5} repo_head={repo_head} prompt_tokens={len(ids)} prompt_sha256={prompt_hash} control_reps={CONTROL_REPS} instrumented_reps={INSTRUMENTED_REPS}",
    )

    def one_token_call():
        started = time.perf_counter()
        tokens = R.identity_run(model, tok, ids, 1)
        wall_ms = (time.perf_counter() - started) * 1000
        return tokens, wall_ms

    warm_tokens, warm_wall = one_token_call()
    phase("WARMUP", f"wall_ms={warm_wall:.6f} stream_sha={sha_stream(warm_tokens)}")
    control_records = []
    phase("PHASE-START", "phase=uninstrumented_control")
    for rep in range(CONTROL_REPS):
        tokens, wall_ms = one_token_call()
        record = {"rep": rep, "wall_ms": wall_ms, "stream_sha": sha_stream(tokens)}
        control_records.append(record)
        phase("CONTROL-REP", json.dumps(record, sort_keys=True))
    phase("PHASE-DONE", "phase=uninstrumented_control")
    control_median = statistics.median(row["wall_ms"] for row in control_records)

    instrumented_records = []
    phase("PHASE-START", "phase=instrumented")
    for rep in range(INSTRUMENTED_REPS):
        dump_path = out / f"instrumented-{rep}.dump"
        lib.mlx_r23_start()
        tokens, wall_ms = one_token_call()
        lib.mlx_r23_stop()
        lib.mlx_r23_dump(str(dump_path).encode())
        metadata, eval_stamps, launch_stamps = read_dump(dump_path)
        record = {
            "rep": rep,
            "wall_ms": wall_ms,
            "stream_sha": sha_stream(tokens),
            "launch_count": metadata.get("launch_count", 0),
            "eval_count": metadata.get("eval_count", 0),
            "recorded_launch_stamps": len(launch_stamps),
            "recorded_eval_stamps": len(eval_stamps),
            "launch_intervals": interval_values(launch_stamps),
            "eval_intervals": interval_values(eval_stamps),
        }
        instrumented_records.append(record)
        phase(
            "INSTRUMENTED-REP",
            f"rep={rep} wall_ms={wall_ms:.6f} stream_sha={record['stream_sha']} launch_count={record['launch_count']} eval_count={record['eval_count']}",
        )
    phase("PHASE-DONE", "phase=instrumented")

    instrumented_median = statistics.median(
        row["wall_ms"] for row in instrumented_records
    )
    instrument_cost_ms = instrumented_median - control_median
    launch_counts = [row["launch_count"] for row in instrumented_records]
    eval_counts = [row["eval_count"] for row in instrumented_records]
    median_launch_count = statistics.median(launch_counts)
    median_eval_count = statistics.median(eval_counts)
    count_ok = all(
        EXPECTED_LAUNCH_MIN <= count <= EXPECTED_LAUNCH_MAX for count in launch_counts
    )
    intervals_ok = all(
        row["launch_count"] == row["recorded_launch_stamps"]
        and row["eval_count"] == row["recorded_eval_stamps"]
        and row["launch_intervals"]
        and row["eval_intervals"]
        for row in instrumented_records
    )

    phase("PHASE-START", "phase=output_gate")
    gate_tokens = R.identity_run(model, tok, ids, 8)
    pin = json.loads((REPO / "harness/pins/phi4-mini.idfull.json").read_text())
    expected_tokens = pin["tokens"][: len(gate_tokens)]
    tokens_match = gate_tokens == expected_tokens
    os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
    logits = model(mx.array([ids], dtype=mx.int32))
    last = logits[:, -1, :]
    mx.eval(last)
    logits_array = np.array(last)
    logits_digest = hashlib.sha256(logits_array.tobytes()).hexdigest()
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    phase("PHASE-DONE", "phase=output_gate")
    phase(
        "OUTPUT-GATE",
        f"tokens_match={tokens_match} stream_sha={sha_stream(gate_tokens)} logits_sha256={logits_digest}",
    )

    control_band_ok = CONTROL_BAND_MIN_MS <= control_median <= CONTROL_BAND_MAX_MS
    output_ok = (
        tokens_match
        and sha_stream(gate_tokens) == EXPECTED_STREAM_8
        and logits_digest == EXPECTED_LOGITS
        and all(row["stream_sha"] == EXPECTED_STREAM_1 for row in control_records)
        and all(row["stream_sha"] == EXPECTED_STREAM_1 for row in instrumented_records)
    )
    if not output_ok:
        status = "GATE_FAIL"
    elif not control_band_ok:
        status = "INSTRUMENT_COST_TOO_HIGH"
    elif not count_ok or not intervals_ok:
        status = "VOID_SAME_WORK_COUNT"
    else:
        status = "R23_COMPLETE"

    excess_eval = median_eval_count - median_launch_count
    excess_launch = median_launch_count - REFERENCE_LAUNCHES
    populations = {}
    for name, count_key, interval_key, excess in (
        ("eval", "eval_count", "eval_intervals", excess_eval),
        ("launch", "launch_count", "launch_intervals", excess_launch),
    ):
        intervals = [
            interval for row in instrumented_records for interval in row[interval_key]
        ]
        stats = interval_stats(intervals)
        count = statistics.median(row[count_key] for row in instrumented_records)
        self_cost_us = instrument_cost_ms * 1000 / count if count else None
        raw_median_us = stats.get("median_us")
        floor_us = (
            raw_median_us - self_cost_us
            if raw_median_us is not None and self_cost_us is not None
            else None
        )
        provisional = (
            floor_us is None
            or self_cost_us is None
            or self_cost_us > raw_median_us / 2
            or floor_us <= 0
        )
        price_ms = floor_us * excess / 1000 if floor_us is not None else None
        populations[name] = {
            "population": name,
            "per_pass_count_median": count,
            "per_pass_counts": eval_counts if name == "eval" else launch_counts,
            "excess_count": excess,
            "excess_basis": (
                "eval-only dispatches in the same pass: eval count minus launch count; no reference eval count claimed"
                if name == "eval"
                else "launch count minus the banked reference launch count 1155"
            ),
            "raw_interval": stats,
            "instrument_self_cost_us_per_call": self_cost_us,
            "floor_us_per_call": floor_us,
            "floor_status": "PROVISIONAL" if provisional else "MEASURED",
            "price_ms": price_ms,
        }
    available_prices = [
        item["price_ms"]
        for item in populations.values()
        if item["price_ms"] is not None
    ]
    smaller_price = min(available_prices) if available_prices else None
    if status != "R23_COMPLETE":
        floor_status = "NOT_PRODUCED"
    elif any(item["floor_status"] == "PROVISIONAL" for item in populations.values()):
        floor_status = "PROVISIONAL"
    else:
        floor_status = "MEASURED"
    for item in populations.values():
        if floor_status == "NOT_PRODUCED":
            item["price_ms"] = None
    if floor_status == "NOT_PRODUCED":
        smaller_price = None
    payload = {
        "status": status,
        "floor_status": floor_status,
        "wheel_md5": actual_md5,
        "repo_head": repo_head,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_hash,
        "control": {
            "reps": control_records,
            "median_ms": control_median,
            "band_ms": [CONTROL_BAND_MIN_MS, CONTROL_BAND_MAX_MS],
            "band_pass": control_band_ok,
        },
        "instrumented": {
            "reps": [public_rep(row) for row in instrumented_records],
            "wall_median_ms": instrumented_median,
            "instrument_cost_ms": instrument_cost_ms,
            "count_pass": count_ok,
            "intervals_pass": intervals_ok,
        },
        "floor_derivation": "raw inter-dispatch host intervals minus population-matched instrument self-cost; no wall remainder",
        "populations": populations,
        "member_analysis": {
            "prices_ms": {name: item["price_ms"] for name, item in populations.items()},
            "smaller_price_ms": smaller_price,
            "pool_ceiling_ms": POOL_CEILING_MS,
            "authorisation": "PENDING_CLOUDY; no member verdict",
        },
        "output_gate": {
            "tokens_match": tokens_match,
            "stream_sha": sha_stream(gate_tokens),
            "logits_sha256": logits_digest,
            "pass": output_ok,
        },
        "r22": (
            "PRIORITY"
            if smaller_price is not None
            and smaller_price < 8
            and status == "R23_COMPLETE"
            else "QUEUED"
        ),
    }
    write_json(out / "results.json", payload)
    phase(
        "TERMINAL",
        f"status={status} floor_status={floor_status} control_median_ms={control_median:.6f} instrumented_wall_median_ms={instrumented_median:.6f} instrument_cost_ms={instrument_cost_ms:.6f}",
    )
    for name, item in populations.items():
        phase(
            "POPULATION",
            f"population={name} count={item['per_pass_count_median']} excess={item['excess_count']} raw_median_us={item['raw_interval'].get('median_us')} self_cost_us={item['instrument_self_cost_us_per_call']} floor_us={item['floor_us_per_call']} floor_status={item['floor_status']} price_ms={item['price_ms']}",
        )
    phase(
        "MEMBER-ANALYSIS",
        f"smaller_price_ms={smaller_price} pool_ceiling_ms={POOL_CEILING_MS} authorisation=PENDING_CLOUDY r22={payload['r22']}",
    )
    phase("DONE", f"status={status} floor_status={floor_status}")
    return 0 if output_ok else 2


if __name__ == "__main__":
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }
        write_json(out_dir / "results.json", payload)
        print(f"R23-ERROR {payload['error']}", flush=True)
        sys.exit(1)
