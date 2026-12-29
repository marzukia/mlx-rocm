#!/usr/bin/env python3
"""R26 corrected same-wheel, same-session launch ruler.

The instrument is enabled only for flag-on reps. All reps use the same wheel,
prompt, process, and model. No device synchronization is added by the instrument.
"""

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

REPO = Path(os.environ["R26_REPO"]).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import itertools

import mlx.core as mx
import run as R
from r26_pointer_gate import matches as pointer_matches
from r26_pointer_gate import parse_engine_line

PAIRS = 3
WARMUP_REPS = 2
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_LAUNCH_MIN = 1886
EXPECTED_LAUNCH_MAX = 1890
EXCESS_LAUNCHES = 733
REFERENCE_LAUNCHES = 1155
POOL_CEILING_MS = 13.567605247713672
PRICED_SHORT_MS = 8.0
SITE_NAMES = {0: "compiled_jit_module", 1: "direct_eager", 2: "hipblaslt_impl"}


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
    print(f"R26-{tag} {message}", flush=True)


def load_lib():
    lib = ctypes.CDLL(str(so_path()))
    for name in ("mlx_r26_reset", "mlx_r26_start", "mlx_r26_stop"):
        getattr(lib, name).argtypes = []
        getattr(lib, name).restype = None
    lib.mlx_r26_dump.argtypes = [ctypes.c_char_p]
    lib.mlx_r26_dump.restype = None
    lib.mlx_r26_cache_engine_dump.argtypes = [ctypes.c_char_p]
    lib.mlx_r26_cache_engine_dump.restype = None
    lib.mlx_r26_cache_snapshot.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 4
    lib.mlx_r26_cache_snapshot.restype = None
    return lib


def cache_snapshot(lib):
    hits = ctypes.c_uint64()
    inserts = ctypes.c_uint64()
    evictions = ctypes.c_uint64()
    resident_bytes = ctypes.c_uint64()
    lib.mlx_r26_cache_snapshot(
        ctypes.byref(hits),
        ctypes.byref(inserts),
        ctypes.byref(evictions),
        ctypes.byref(resident_bytes),
    )
    return {
        "hits": int(hits.value),
        "inserts": int(inserts.value),
        "evictions": int(evictions.value),
        "resident_bytes": int(resident_bytes.value),
    }


def engine_dump(lib, path):
    lib.mlx_r26_cache_engine_dump(str(path).encode())
    return Path(path).read_text().strip()


def read_dump(path):
    metadata = {}
    site_counts = {}
    recorded_site_counts = {site: 0 for site in SITE_NAMES}
    stamps = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("R26_DUMP "):
            for item in line.split()[1:]:
                key, value = item.split("=", 1)
                metadata[key] = int(value)
        elif line.startswith("S "):
            _, site, count = line.split()
            site_counts[int(site)] = int(count)
        elif line.startswith("L "):
            _, site, stamp = line.split()
            site = int(site)
            recorded_site_counts[site] += 1
            stamps.append(int(stamp))
    return metadata, site_counts, recorded_site_counts, stamps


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
        "max_ns": ordered[-1],
        "median_us": median / 1000,
        "p95_us": ordered[p95_index] / 1000,
        "max_us": ordered[-1] / 1000,
    }


def public_rep(record):
    return {
        key: value for key, value in record.items() if not key.endswith("_intervals")
    }


def state_delta(before, after):
    return {
        "hits": after["hits"] - before["hits"],
        "inserts": after["inserts"] - before["inserts"],
        "evictions": after["evictions"] - before["evictions"],
        "resident_bytes": after["resident_bytes"],
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r26_corrected_probe.py MODEL_SRC OUT_DIR")
    model_src, out_arg = sys.argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R26_EXPECTED_SO_MD5"]
    actual_md5 = md5_file(so_path())
    if actual_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {actual_md5} != {expected_md5}")
    lib = load_lib()
    lib.mlx_r26_reset()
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
        f"wheel_md5={actual_md5} repo_head={repo_head} prompt_tokens={len(ids)} prompt_sha256={prompt_hash} pairs={PAIRS} warmup_reps={WARMUP_REPS} population=kernel_launches",
    )

    def one_token_call():
        started = time.perf_counter()
        tokens = R.identity_run(model, tok, ids, 1)
        wall_ms = (time.perf_counter() - started) * 1000
        return tokens, wall_ms

    for warm in range(WARMUP_REPS):
        tokens, wall_ms = one_token_call()
        phase(
            "WARMUP",
            f"rep={warm} wall_ms={wall_ms:.6f} stream_sha={sha_stream(tokens)}",
        )

    pointer_snapshot = cache_snapshot(lib)
    pointer_engine_line = engine_dump(lib, out / "engine-stats-warmup.txt")
    pointer_ok = pointer_matches(pointer_snapshot, pointer_engine_line)
    known_good = {
        "hits": 125,
        "inserts": 125,
        "evictions": 0,
        "resident_bytes": 6272581632,
    }
    phase(
        "POINTER-GATE",
        f"snapshot={json.dumps(pointer_snapshot, sort_keys=True)} engine={pointer_engine_line} pass={pointer_ok} known_good_match={pointer_snapshot == known_good}",
    )
    if not pointer_ok:
        write_json(
            out / "results.json",
            {
                "status": "POINTER_PLUMBING",
                "wheel_md5": actual_md5,
                "repo_head": repo_head,
                "prompt_sha256": prompt_hash,
                "pointer_gate": {
                    "pass": False,
                    "snapshot": pointer_snapshot,
                    "engine": parse_engine_line(pointer_engine_line),
                },
            },
        )
        phase("TERMINAL", "status=POINTER_PLUMBING")
        return 2

    def run_rep(arm, pair):
        before = cache_snapshot(lib)
        if arm == "flag_on":
            lib.mlx_r26_start()
        else:
            lib.mlx_r26_stop()
        tokens, wall_ms = one_token_call()
        dump_path = None
        metadata = {}
        site_counts = {}
        recorded_site_counts = {}
        stamps = []
        if arm == "flag_on":
            lib.mlx_r26_stop()
            dump_path = out / f"instrumented-{pair}.dump"
            lib.mlx_r26_dump(str(dump_path).encode())
            metadata, site_counts, recorded_site_counts, stamps = read_dump(dump_path)
        after = cache_snapshot(lib)
        rep_engine_line = engine_dump(lib, out / f"engine-stats-{arm}-{pair}.txt")
        rep_pointer_ok = pointer_matches(after, rep_engine_line)
        delta = state_delta(before, after)
        record = {
            "arm": arm,
            "pair": pair,
            "wall_ms": wall_ms,
            "stream_sha": sha_stream(tokens),
            "state_before": before,
            "state_after": after,
            "hits": delta["hits"],
            "inserts": delta["inserts"],
            "evictions": delta["evictions"],
            "resident_bytes": delta["resident_bytes"],
            "regime": "STEADY" if delta["hits"] > 0 else "HITS_ZERO",
            "instrument_enabled": arm == "flag_on",
            "pointer_gate_pass": rep_pointer_ok,
            "engine_counters": parse_engine_line(rep_engine_line),
        }
        if arm == "flag_on":
            record.update(
                {
                    "launch_count": metadata.get("launch_count", 0),
                    "site_counts": {
                        SITE_NAMES[site]: site_counts.get(site, 0)
                        for site in SITE_NAMES
                    },
                    "site_sum": sum(site_counts.get(site, 0) for site in SITE_NAMES),
                    "recorded_site_counts": {
                        SITE_NAMES[site]: recorded_site_counts.get(site, 0)
                        for site in SITE_NAMES
                    },
                    "recorded_launch_stamps": len(stamps),
                    "launch_intervals": interval_values(stamps),
                }
            )
        phase("REP", json.dumps(public_rep(record), sort_keys=True))
        return record

    phase("PHASE-START", "phase=paired_arms")
    pairs = []
    for pair in range(PAIRS):
        off = run_rep("flag_off", pair)
        on = run_rep("flag_on", pair)
        pairs.append({"pair": pair, "flag_off": off, "flag_on": on})
    phase("PHASE-DONE", "phase=paired_arms")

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
    output_ok = (
        tokens_match
        and sha_stream(gate_tokens) == EXPECTED_STREAM_8
        and logits_digest == EXPECTED_LOGITS
        and all(
            row["stream_sha"] == EXPECTED_STREAM_1
            for pair in pairs
            for row in (pair["flag_off"], pair["flag_on"])
        )
    )
    phase(
        "OUTPUT-GATE",
        f"tokens_match={tokens_match} stream_sha={sha_stream(gate_tokens)} logits_sha256={logits_digest} pass={output_ok}",
    )

    off_records = [pair["flag_off"] for pair in pairs]
    on_records = [pair["flag_on"] for pair in pairs]
    steady_off = [row for row in off_records if row["regime"] == "STEADY"]
    steady_on = [row for row in on_records if row["regime"] == "STEADY"]
    off_median = (
        statistics.median(row["wall_ms"] for row in steady_off) if steady_off else None
    )
    on_median = (
        statistics.median(row["wall_ms"] for row in steady_on) if steady_on else None
    )
    instrument_cost_ms = (
        on_median - off_median
        if off_median is not None and on_median is not None
        else None
    )
    launch_counts = [row["launch_count"] for row in on_records]
    median_launch_count = statistics.median(launch_counts)
    coverage_ok = all(
        EXPECTED_LAUNCH_MIN <= row["site_sum"] <= EXPECTED_LAUNCH_MAX
        and row["launch_count"] == row["site_sum"]
        and row["recorded_launch_stamps"] == row["launch_count"]
        and row["site_counts"] == row["recorded_site_counts"]
        for row in on_records
    )
    intervals_ok = all(row["launch_intervals"] for row in on_records)
    state_rows = []
    state_ok = True
    for pair in pairs:
        off = pair["flag_off"]
        on = pair["flag_on"]
        off_signature = [
            off["hits"],
            off["inserts"],
            off["evictions"],
            off["resident_bytes"],
        ]
        on_signature = [
            on["hits"],
            on["inserts"],
            on["evictions"],
            on["resident_bytes"],
        ]
        pair_ok = (
            off["regime"] == "STEADY"
            and on["regime"] == "STEADY"
            and off_signature == on_signature
        )
        state_ok = state_ok and pair_ok
        state_rows.append(
            {
                "pair": pair["pair"],
                "pass": pair_ok,
                "flag_off_regime": off["regime"],
                "flag_on_regime": on["regime"],
                "flag_off_signature": off_signature,
                "flag_on_signature": on_signature,
            }
        )
    phase("STATE", json.dumps(state_rows, sort_keys=True))
    pointer_ok_all = pointer_ok and all(
        row["pointer_gate_pass"]
        for pair in pairs
        for row in (pair["flag_off"], pair["flag_on"])
    )
    phase("POINTER-GATE-SUMMARY", f"pass={pointer_ok_all} reps_checked={1 + 2 * PAIRS}")

    all_intervals = [
        interval for row in on_records for interval in row["launch_intervals"]
    ]
    raw_stats = interval_stats(all_intervals)
    raw_median_us = raw_stats.get("median_us")
    self_cost_us = (
        instrument_cost_ms * 1000 / median_launch_count
        if instrument_cost_ms is not None and median_launch_count
        else None
    )
    net_floor_us = (
        raw_median_us - self_cost_us
        if raw_median_us is not None and self_cost_us is not None
        else None
    )
    negative_floor = net_floor_us is not None and net_floor_us <= 0
    if not pointer_ok_all:
        status = "POINTER_PLUMBING"
    elif not output_ok:
        status = "GATE_FAIL"
    elif not coverage_ok or not intervals_ok:
        status = "VOID_COVERAGE"
    elif not state_ok:
        status = "VOID_STATE"
    elif raw_median_us is None or self_cost_us is None:
        status = "VOID_COVERAGE"
    elif negative_floor:
        status = "ABORT_NEGATIVE_FLOOR"
    else:
        status = "R26_COMPLETE"
    floor_published = (
        status == "R26_COMPLETE" and net_floor_us is not None and net_floor_us > 0
    )
    measured_excess_launch = median_launch_count - REFERENCE_LAUNCHES
    measured_price_ms = (
        net_floor_us * measured_excess_launch / 1000 if floor_published else None
    )
    fixed_733_price_ms = (
        net_floor_us * EXCESS_LAUNCHES / 1000 if floor_published else None
    )
    price_ms = measured_price_ms
    if price_ms is None:
        decision = "NOT_PUBLISHED"
    elif price_ms < PRICED_SHORT_MS:
        decision = "PRICED_SHORT_DISPATCH_LEVER_CLOSED"
    elif price_ms <= POOL_CEILING_MS:
        decision = "BUILD_CANDIDATE"
    else:
        decision = "RULER_REJECTED_PRICE_EXCEEDS_POOL"
    floor_status = (
        "MEASURED_NET"
        if floor_published
        else (
            "ABORT_NEGATIVE_FLOOR"
            if status == "ABORT_NEGATIVE_FLOOR"
            else "NOT_PRODUCED"
        )
    )
    per_site_table = {
        "population": "kernel launches",
        "stamped_rows_population": "trace rows at the three instrument call sites",
        "kernel_launches_in_pass_population": "kernel launches executed in the measured pass",
        "expected_sum": [EXPECTED_LAUNCH_MIN, EXPECTED_LAUNCH_MAX],
        "site_names": SITE_NAMES,
        "reps": [
            {
                "pair": row["pair"],
                "site_counts": row["site_counts"],
                "site_sum": row["site_sum"],
                "launch_count": row["launch_count"],
                "recorded_site_counts": row["recorded_site_counts"],
                "coverage_pass": EXPECTED_LAUNCH_MIN
                <= row["site_sum"]
                <= EXPECTED_LAUNCH_MAX,
            }
            for row in on_records
        ],
    }
    write_json(out / "per-site-table.json", per_site_table)
    lines = [
        "# R26 per-site launch table",
        "",
        "Population: kernel launches.",
        "Stamped rows: trace rows at the three instrument call sites.",
        "Kernel launches in pass: launches executed in the measured pass.",
        "",
    ]
    for row in per_site_table["reps"]:
        lines.append(
            "pair={pair} compiled_jit_module={compiled_jit_module} direct_eager={direct_eager} hipblaslt_impl={hipblaslt_impl} sum={site_sum} coverage_pass={coverage_pass}".format(
                pair=row["pair"],
                compiled_jit_module=row["site_counts"]["compiled_jit_module"],
                direct_eager=row["site_counts"]["direct_eager"],
                hipblaslt_impl=row["site_counts"]["hipblaslt_impl"],
                site_sum=row["site_sum"],
                coverage_pass=row["coverage_pass"],
            )
        )
    (out / "per-site-table.md").write_text("\n".join(lines) + "\n")
    payload = {
        "status": status,
        "wheel_md5": actual_md5,
        "repo_head": repo_head,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_hash,
        "population": "kernel launches",
        "stamped_rows_population": "trace rows at the three instrument call sites",
        "kernel_launches_in_pass_population": "kernel launches executed in the measured pass",
        "pairs": PAIRS,
        "pointer_gate": {
            "pass": pointer_ok_all,
            "warmup_snapshot": pointer_snapshot,
            "warmup_engine": parse_engine_line(pointer_engine_line),
            "known_good_match": pointer_snapshot == known_good,
            "reps_checked": 1 + 2 * PAIRS,
        },
        "coverage": {
            "pass": coverage_ok and intervals_ok,
            "expected_sum": [EXPECTED_LAUNCH_MIN, EXPECTED_LAUNCH_MAX],
            "per_rep_sums": [row["site_sum"] for row in on_records],
            "per_site_counts": [row["site_counts"] for row in on_records],
        },
        "arms": {
            "flag_off": {
                "wall_median_ms": off_median,
                "steady_reps_used": len(steady_off),
                "hits_zero_reps_excluded": len(off_records) - len(steady_off),
                "reps": [public_rep(row) for row in off_records],
            },
            "flag_on": {
                "wall_median_ms": on_median,
                "steady_reps_used": len(steady_on),
                "hits_zero_reps_excluded": len(on_records) - len(steady_on),
                "reps": [public_rep(row) for row in on_records],
            },
        },
        "state": {"pass": state_ok, "pairs": state_rows},
        "floor": {
            "raw_median_interlaunch_us": raw_median_us,
            "raw_interval": raw_stats,
            "instrumented_wall_median_ms": on_median,
            "flag_off_wall_median_ms": off_median,
            "instrument_cost_ms": instrument_cost_ms,
            "launch_count": median_launch_count,
            "self_cost_us_per_call": self_cost_us,
            "net_floor_us": net_floor_us,
            "floor_status": floor_status,
            "published_floor_us": net_floor_us if floor_published else None,
            "reference_launches": REFERENCE_LAUNCHES,
            "measured_excess_launches": measured_excess_launch,
            "measured_price_ms": measured_price_ms,
            "fixed_733_excess_launches": EXCESS_LAUNCHES,
            "fixed_733_price_ms": fixed_733_price_ms,
            "price_ms": price_ms,
            "decision": decision,
            "pool_ceiling_ms": POOL_CEILING_MS,
            "priced_short_ms": PRICED_SHORT_MS,
        },
        "output_gate": {
            "tokens_match": tokens_match,
            "stream_sha": sha_stream(gate_tokens),
            "logits_sha256": logits_digest,
            "pass": output_ok,
        },
    }
    write_json(out / "results.json", payload)
    phase(
        "FLOOR",
        f"raw_median_interlaunch_us={raw_median_us} self_cost_us_per_call={self_cost_us} net_floor_us={net_floor_us} launch_count={median_launch_count} floor_status={floor_status} status={status}",
    )
    phase(
        "PRICE",
        f"measured_E={measured_excess_launch} price_ms={measured_price_ms} fixed_733_E={EXCESS_LAUNCHES} fixed_733_price_ms={fixed_733_price_ms} decision={decision} pool_ceiling_ms={POOL_CEILING_MS}",
    )
    phase(
        "TERMINAL", f"status={status} floor_status={floor_status} decision={decision}"
    )
    phase("DONE", f"status={status}")
    return 0 if status == "R26_COMPLETE" else 2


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
        print(f"R26-ERROR {payload['error']}", flush=True)
        sys.exit(1)
