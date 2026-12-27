#!/usr/bin/env python3
"""R283 multi-face observer with runtime provenance and death fields."""

import ctypes
import hashlib
import importlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(
    os.environ.get("R269_REPO", str(Path(__file__).resolve().parents[1]))
).resolve()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))
import run as R

EXPECTED_SO = os.environ.get("R269_EXPECTED_SO_MD5", "2c9dfd4e5611b5defd39e3d745d4c95d")
EXPECTED_GENERATE = os.environ.get(
    "R283_EXPECTED_GENERATE", "b6d0fc6763a7cabedff830e8ea7ab1e7"
)
EXPECTED_CACHE = os.environ.get(
    "R283_EXPECTED_CACHE", "b42ec192015b9ec61f8645eed49922f7"
)
CACHE_SNAPSHOT_SO = os.environ.get(
    "R283_CACHE_SNAPSHOT_SO", "/var/tmp/r283-cache-probe-jimmy.so"
)
CACHE_SNAPSHOT_LIB = ctypes.CDLL(CACHE_SNAPSHOT_SO)
N_REPS = int(os.environ.get("R269_REPS", "10"))
FACES = {"phi4-mini": {"prompt_tokens": 978}}


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_sha(tokens):
    return hashlib.sha256((" ".join(map(str, tokens))).encode()).hexdigest()


def cache_snapshot():
    values = (ctypes.c_uint64 * 4)()
    CACHE_SNAPSHOT_LIB.r283_cache_snapshot(values)
    result = {
        "cached_block_count": int(values[0]),
        "cache_bytes": int(values[1]),
        "active_bytes": int(values[2]),
        "cache_memory_bytes": int(values[3]),
    }
    if result["active_bytes"] != mx.get_active_memory():
        raise RuntimeError("cache snapshot active-memory mismatch")
    if result["cache_memory_bytes"] != mx.get_cache_memory():
        raise RuntimeError("cache snapshot cache-memory mismatch")
    return result


def source_line(path, needle):
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if needle in line:
            return number
    raise RuntimeError(f"source line not found: {needle} in {path}")


def holder_check():
    foreign = []
    self_pid = os.getpid()
    for maps in Path("/proc").glob("[0-9]*/maps"):
        pid = int(maps.parent.name)
        if pid == self_pid:
            continue
        try:
            lines = maps.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if "libmlx.so" in line:
                parts = line.split()
                foreign.append(
                    {"pid": pid, "path": parts[-1] if len(parts) >= 6 else "unknown"}
                )
                break
    allow_foreign = os.environ.get("R269_ALLOW_FOREIGN_HOLDER") == "1"
    status = (
        "FAIL" if foreign and not allow_foreign else ("ALLOWED" if foreign else "PASS")
    )
    print(
        "R269-HOLDER-CHECK "
        + json.dumps(
            {
                "status": status,
                "foreign_holders": foreign,
                "self_pid": self_pid,
                "allow_foreign": allow_foreign,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if foreign and not allow_foreign:
        raise RuntimeError("foreign libmlx holder before first repetition")


def so_base():
    with open("/proc/self/maps") as handle:
        for line in handle:
            if "libmlx.so" in line:
                return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


def load_alloc_offsets(path):
    names = {
        "mlx::core::rocm::alloc_malloc_failures": "malloc_failures",
        "mlx::core::rocm::alloc_active_cache_peak": "active_cache_peak",
        "mlx::core::rocm::alloc_evict_freed_calls": "evict_freed_calls",
        "mlx::core::rocm::alloc_cache_reclaimed_bytes": "cache_reclaimed_bytes",
    }
    output = subprocess.check_output(["nm", "-C", str(path)], text=True)
    found = {}
    for line in output.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[2] in names:
            found[names[parts[2]]] = int(parts[0], 16)
    missing = [name for name in names.values() if name not in found]
    if missing:
        raise RuntimeError("allocator symbols missing: {}".format(",".join(missing)))
    return found


def card_free_bytes():
    proc = subprocess.run(
        ["/opt/rocm/bin/rocm-smi", "--showmeminfo", "vram"],
        check=False,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("rocm-smi memory probe failed")
    total = None
    used = None
    for line in proc.stdout.splitlines():
        if not line.startswith("GPU[0]"):
            continue
        if "VRAM Total Memory (B):" in line:
            total = int(line.rsplit(" ", 1)[1])
        elif "VRAM Total Used Memory (B):" in line:
            used = int(line.rsplit(" ", 1)[1])
    if total is None or used is None:
        raise RuntimeError("VRAM counters missing")
    return total - used


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in FACES or sys.argv[4] not in {"0", "1"}:
        raise SystemExit("usage: r283_probe.py FACE MODEL_SRC OUT_DIR RELEASE")
    face, model_src, out_dir, release = sys.argv[1:]
    if N_REPS < 2:
        raise RuntimeError("R269_REPS must be at least 2")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MLX_ROCM_PREFILL_CACHE_RELEASE"] = release
    so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = md5_file(so_path)
    if wheel_md5 != EXPECTED_SO:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    holder_check()
    alloc_offsets = load_alloc_offsets(so_path)
    alloc_base = so_base()

    def alloc_snapshot():
        return {
            name: ctypes.c_uint64.from_address(alloc_base + offset).value
            for name, offset in alloc_offsets.items()
        }

    mx.set_default_device(mx.gpu)
    model, tok, _model_dir = R.load_engine(model_src)
    generate = importlib.import_module("mlx_lm.generate")
    cache = importlib.import_module("mlx_lm.models.cache")
    generate_path = Path(generate.__file__).resolve()
    cache_path = Path(cache.__file__).resolve()
    generate_md5 = md5_file(generate_path)
    cache_md5 = md5_file(cache_path)
    if generate_md5 != EXPECTED_GENERATE or cache_md5 != EXPECTED_CACHE:
        raise RuntimeError("model-package digest mismatch")
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    expected_tokens = FACES[face].get("prompt_tokens")
    if expected_tokens is not None and len(ids) != expected_tokens:
        raise RuntimeError(f"prompt length mismatch: {len(ids)}")
    run_path = Path(R.__file__).resolve()
    region_line = source_line(run_path, "def identity_run")
    knob_line = source_line(
        generate_path, 'os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE"'
    )
    arm = "ON" if release == "1" else "OFF"
    process_id = os.environ.get("R269_PROCESS_ID", "unknown")
    env = {
        "face": face,
        "process_id": process_id,
        "arm": arm,
        "release_knob": os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE"),
        "wheel_so_md5": wheel_md5,
        "generate_py": str(generate_path),
        "generate_py_md5": generate_md5,
        "cache_py": str(cache_path),
        "cache_py_md5": cache_md5,
        "region_file": str(run_path),
        "region_line": region_line,
        "knob_file": str(generate_path),
        "knob_line": knob_line,
        "prompt_tokens": len(ids),
        "prompt_sha256": hashlib.sha256((" ".join(map(str, ids))).encode()).hexdigest(),
        "repo_head": __import__("subprocess")
        .check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True)
        .strip(),
        "device": str(mx.default_device()),
    }
    print("R269-ENV " + json.dumps(env, sort_keys=True), flush=True)
    records = []
    for rep in range(N_REPS):
        cache_before = cache_snapshot()
        alloc_before = alloc_snapshot()
        free_before = card_free_bytes()
        started = time.perf_counter()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "release_knob": release,
            "wall_unit": "ms",
        }
        try:
            tokens = R.identity_run(model, tok, ids, 1)
            record.update(
                {
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    "generated_token_ids": tokens,
                    "stream_sha": stream_sha(tokens),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record.update(
                {
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                }
            )
            allocation_match = re.search(r"Unable to allocate (\\d+) bytes", str(exc))
            record["requested_allocation_bytes"] = (
                int(allocation_match.group(1)) if allocation_match else None
            )
        cache_after = cache_snapshot()
        alloc_after = alloc_snapshot()
        free_after = card_free_bytes()
        failure_delta = alloc_after["malloc_failures"] - alloc_before["malloc_failures"]
        if failure_delta < 0:
            raise RuntimeError("allocation failure counter decreased")
        record.update(
            {
                "free_card_memory_before_bytes": free_before,
                "free_card_memory_after_bytes": free_after,
                "allocation_failures_before": alloc_before["malloc_failures"],
                "allocation_failures_after": alloc_after["malloc_failures"],
                "allocation_failures_delta": failure_delta,
                "active_cache_peak_bytes": alloc_after["active_cache_peak"],
                "cache_reclaimed_bytes": alloc_after["cache_reclaimed_bytes"],
                "cache_bytes_before_prompt": cache_before["cache_bytes"],
                "cache_bytes_after_prompt": cache_after["cache_bytes"],
                "active_bytes_before_prompt": cache_before["active_bytes"],
                "active_bytes_after_prompt": cache_after["active_bytes"],
                "cached_block_count_before_prompt": cache_before["cached_block_count"],
                "cached_block_count_after_prompt": cache_after["cached_block_count"],
                "cache_memory_before_bytes": cache_before["cache_memory_bytes"],
                "cache_memory_after_bytes": cache_after["cache_memory_bytes"],
                "wheel_so_md5": wheel_md5,
            }
        )
        records.append(record)
        print("R269-REP " + json.dumps(record, sort_keys=True), flush=True)
        if "error" in record:
            break
    steady = [
        record for record in records if not record["cold"] and "error" not in record
    ]
    walls = [record["wall_ms"] for record in steady]
    gen8_sha = ""
    gen8_error = ""
    if len(records) > 0:
        try:
            gen8_tokens = R.identity_run(model, tok, ids, 8)
            gen8_sha = stream_sha(gen8_tokens)
            print(
                "R269-GEN8 "
                + json.dumps(
                    {
                        "process_id": process_id,
                        "arm": arm,
                        "tokens": len(gen8_tokens),
                        "stream_sha": gen8_sha,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            gen8_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    stable = bool(steady) and len({record.get("stream_sha") for record in steady}) == 1
    required_counter_fields = {
        "cache_bytes_before_prompt",
        "cache_bytes_after_prompt",
        "active_bytes_before_prompt",
        "active_bytes_after_prompt",
        "cached_block_count_before_prompt",
        "cached_block_count_after_prompt",
        "wall_ms",
        "wall_unit",
        "release_knob",
        "wheel_so_md5",
    }
    counters_present = all(
        all(field in record for field in required_counter_fields) for record in records
    )
    valid = (
        len(records) == N_REPS
        and len(steady) == N_REPS - 1
        and stable
        and bool(gen8_sha)
        and not gen8_error
        and counters_present
    )
    payload = dict(env)
    payload.update(
        {
            "reps": records,
            "steady": {
                "walls_ms": walls,
                "median_ms": statistics.median(walls) if walls else None,
                "spread_ms": max(walls) - min(walls) if walls else None,
            },
            "gen8_sha": gen8_sha,
            "gen8_error": gen8_error,
            "stream_stable": stable,
            "valid": valid,
            "counters_present": counters_present,
        }
    )
    (out / (f"{face}-{arm}.json")).write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "R269-FACE-DONE "
        + json.dumps(
            {
                "process_id": process_id,
                "arm": arm,
                "valid": valid,
                "rc": 0 if valid else 2,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if valid else 2


if __name__ == "__main__":
    sys.exit(main())
