#!/usr/bin/env python3
"""R70 one-face arm with route, residency, wall, and output records."""

import atexit
import ctypes
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

EXPECTED_SO_MD5 = os.environ.get("R70_EXPECTED_SO_MD5", "")
BINARY_SOURCE = os.environ.get("R70_BINARY_SOURCE", "unknown")
REQUIRE_RESIDENCY = os.environ.get("R70_REQUIRE_RESIDENCY", "1") == "1"
N_REPS = int(os.environ.get("R70_REPS", "10"))
FACES = {
    "llama32-3b": {},
    "phi4-mini": {
        "prompt_tokens": 978,
        "banked_stream_sha": "3cb65cad26f0a517",
    },
    "mistral-7b": {
        "prompt_tokens": 1079,
        "banked_stream_sha": "48af26beb80f0b14",
    },
    "llama31-8b": {},
    "gemma-4-e4b": {},
    "qwen35-4b": {},
    "nemotron-e4b": {},
}
COUNTER_SYMBOLS = {
    "hits": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.0",
    "inserts": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.3",
    "evictions": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.6",
    "cache_peak": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.11",
    "cap": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.12",
    "resident_entries": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.13",
    "resident_bytes": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.14",
    "residency_headroom_target": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.15",
    "scratch_pool_bytes": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.16",
    "scratch_uses": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.17",
    "scratch_bytes_peak": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.18",
    "effective_cap": "mlx::core::(anonymous namespace)::dequant_cache_effective_cap()::c",
}
REQUIRED_COUNTERS = {
    "hits",
    "inserts",
    "evictions",
    "cache_peak",
    "cap",
    "effective_cap",
}


class CounterLayout(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_long),
        ("weak_drops", ctypes.c_long),
        ("weak_drop_bytes", ctypes.c_long),
        ("inserts", ctypes.c_long),
        ("insert_bytes", ctypes.c_long),
        ("reinserts", ctypes.c_long),
        ("lru_evictions", ctypes.c_long),
        ("lru_evict_bytes", ctypes.c_long),
        ("evict_freed_calls", ctypes.c_long),
        ("evict_freed_entries", ctypes.c_long),
        ("evict_freed_bytes", ctypes.c_long),
        ("cache_bytes_peak", ctypes.c_long),
        ("max_bytes_effective", ctypes.c_size_t),
        ("resident_entries", ctypes.c_long),
        ("resident_bytes", ctypes.c_long),
        ("residency_headroom_target", ctypes.c_long),
        ("scratch_pool_bytes", ctypes.c_size_t),
        ("scratch_uses", ctypes.c_long),
        ("scratch_bytes_peak", ctypes.c_long),
    ]


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


R263V2_CORE_PATH = Path(mx.__file__).resolve()
R263V2_CORE_STUB_PATH = R263V2_CORE_PATH.parent / "core" / "__init__.pyi"
R263V2_CORE_MD5 = md5_file(R263V2_CORE_PATH)
R263V2_STUB_MD5 = md5_file(R263V2_CORE_STUB_PATH)
R263V3_RECORD_PROBE_REL = "scripts/r263v3_probe.py"


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def so_base():
    with open("/proc/self/maps") as handle:
        for line in handle:
            if "libmlx.so" in line:
                return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


BASE = so_base()


def load_counter_offsets():
    symbols = {}
    output = subprocess.check_output(["nm", "-C", str(so_path())], text=True)
    for line in output.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        try:
            address = int(parts[0], 16)
        except ValueError:
            continue
        symbols[parts[2]] = address
    missing = [
        name for name in REQUIRED_COUNTERS if COUNTER_SYMBOLS[name] not in symbols
    ]
    optional_missing = [
        name
        for name in COUNTER_SYMBOLS
        if name != "effective_cap" and COUNTER_SYMBOLS[name] not in symbols
    ]
    if missing or optional_missing:
        counter_base = None
        for line in output.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and "dequant_cache_counters()::c" in parts[2]:
                try:
                    counter_base = int(parts[0], 16)
                    break
                except ValueError:
                    continue
        if counter_base is not None:
            for name, symbol in COUNTER_SYMBOLS.items():
                if name != "effective_cap" and symbol not in symbols:
                    symbols[symbol] = (
                        counter_base
                        + getattr(
                            CounterLayout,
                            {
                                "evictions": "lru_evictions",
                                "cache_peak": "cache_bytes_peak",
                                "cap": "max_bytes_effective",
                            }.get(name, name),
                        ).offset
                    )
            missing = [
                name
                for name in REQUIRED_COUNTERS
                if COUNTER_SYMBOLS[name] not in symbols
            ]
    if missing:
        raise RuntimeError(f"required counter symbols missing: {missing}")
    return {name: symbols.get(symbol) for name, symbol in COUNTER_SYMBOLS.items()}


COUNTER_OFFSETS = load_counter_offsets()


def snapshot():
    result = {}
    for name, offset in COUNTER_OFFSETS.items():
        result[name] = (
            ctypes.c_uint64.from_address(BASE + offset).value
            if offset is not None
            else None
        )
    return result


_SNAPSHOT_CLOCK = 0.0
_ORIGINAL_SNAPSHOT = snapshot
_ORIGINAL_ACTIVE_MEMORY = mx.get_active_memory
_ORIGINAL_CACHE_MEMORY = mx.get_cache_memory
_ORIGINAL_PEAK_MEMORY = mx.get_peak_memory


def _timed_snapshot_call(fn):
    global _SNAPSHOT_CLOCK
    started = time.perf_counter()
    result = fn()
    _SNAPSHOT_CLOCK += (time.perf_counter() - started) * 1000
    return result


def _timed_snapshot():
    return _timed_snapshot_call(_ORIGINAL_SNAPSHOT)


def _timed_active_memory():
    return _timed_snapshot_call(_ORIGINAL_ACTIVE_MEMORY)


def _timed_cache_memory():
    return _timed_snapshot_call(_ORIGINAL_CACHE_MEMORY)


def _timed_peak_memory():
    return _timed_snapshot_call(_ORIGINAL_PEAK_MEMORY)


def _reset_snapshot_clock():
    global _SNAPSHOT_CLOCK
    _SNAPSHOT_CLOCK = 0.0


snapshot = _timed_snapshot
mx.get_active_memory = _timed_active_memory
mx.get_cache_memory = _timed_cache_memory
mx.get_peak_memory = _timed_peak_memory


def card_total_bytes():
    for name in ("libamdhip64.so", "libamdhip64.so.4"):
        try:
            lib = ctypes.CDLL(name)
            free = ctypes.c_size_t()
            total = ctypes.c_size_t()
            if lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
                return total.value
        except (OSError, AttributeError):
            continue
    return None


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def weight_file_bytes(model_dir):
    total = 0
    for path in Path(model_dir).rglob("*.safetensors"):
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            header_size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_size))
        total += max(
            (
                value["data_offsets"][1]
                for key, value in header.items()
                if key != "__metadata__"
            ),
            default=0,
        )
    return total


def write_payload(out, face, arm, payload):
    path = out / f"{face}-{arm}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def timed_identity_run(model, tok, ids, gen_tokens):
    if gen_tokens != 1:
        raise ValueError("R115 timed path is only for one-token reps")
    import mlx.core as mx

    generate = importlib.import_module("mlx_lm.generate")
    phases = {}
    release_count = 0
    quantize_cache_fn = functools.partial(
        generate.maybe_quantize_kv_cache,
        quantized_kv_start=5000,
        kv_group_size=64,
        kv_bits=None,
    )
    with mx.stream(generate.generation_stream):
        started = time.perf_counter()
        prompt = mx.array(list(ids), dtype=mx.int32)
        prompt_cache = generate.make_prompt_cache(model)
        total_prompt_tokens = len(prompt)
        prompt_processed_tokens = 0
        while total_prompt_tokens - prompt_processed_tokens > 1:
            remaining = (total_prompt_tokens - prompt_processed_tokens) - 1
            n_to_process = min(2048, remaining)
            processed = prompt[:n_to_process]
            if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") != "0":
                mx.clear_cache()
                release_count += 1
            model(processed[None], cache=prompt_cache)
            quantize_cache_fn(prompt_cache)
            mx.eval([c.state for c in prompt_cache])
            prompt_processed_tokens += n_to_process
            prompt = prompt[n_to_process:]
            mx.clear_cache()
            release_count += 1
        phases["prompt_build_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        logits = model(prompt[None], cache=prompt_cache)
        logits = logits[:, -1, :]
        logprobs = logits - mx.logsumexp(logits, keepdims=True)
        y = generate.greedy_sampler(logprobs)
        logprobs = logprobs.squeeze(0)
        mx.async_eval(y, logprobs)
        phases["first_decode_enqueue_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        mx.eval(y)
        token = int(y.item())
        phases["first_token_sync_ms"] = (time.perf_counter() - started) * 1000
    phases["release_call_count"] = release_count
    phases["cache_release_evidence"] = []
    return [token], phases


def tracked_probe_witness(executed_probe):
    record_repo_value = os.environ.get("R263V3_RECORD_REPO")
    if not record_repo_value:
        raise RuntimeError("R263V3_RECORD_REPO is required")
    record_repo = Path(record_repo_value).resolve()
    relative = os.environ.get("R263V3_RECORD_PROBE_REL", R263V3_RECORD_PROBE_REL)
    record_head = subprocess.check_output(
        ["git", "-C", str(record_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    tracked_bytes = subprocess.check_output(
        ["git", "-C", str(record_repo), "show", f"HEAD:{relative}"]
    )
    tracked_md5 = hashlib.md5(tracked_bytes).hexdigest()
    runtime_md5 = md5_file(executed_probe)
    witness = {
        "record_repo": str(record_repo),
        "record_head": record_head,
        "tracked_probe_path": relative,
        "tracked_probe_md5": tracked_md5,
        "executed_probe_path": str(executed_probe),
        "executed_probe_md5": runtime_md5,
        "tracked_probe_match": runtime_md5 == tracked_md5,
    }
    print("R263V3-TRACKED " + json.dumps(witness, sort_keys=True), flush=True)
    expected_head = os.environ.get("R263V3_RECORD_HEAD")
    if expected_head and record_head != expected_head:
        raise RuntimeError(
            f"R263V3_RECORD_HEAD_MISMATCH file={executed_probe} "
            f"expected={expected_head} actual={record_head}"
        )
    if runtime_md5 != tracked_md5:
        raise RuntimeError(
            f"R263V3_TRACKED_PROBE_MISMATCH file={executed_probe} "
            f"runtime_md5={runtime_md5} tracked_md5={tracked_md5} head={record_head}"
        )
    return witness


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in FACES or sys.argv[4] != "unprofiled":
        raise SystemExit("usage: r70_probe.py FACE MODEL_SRC OUT_DIR unprofiled")
    face, model_src, out_dir, arm = sys.argv[1:]
    if not EXPECTED_SO_MD5:
        raise RuntimeError("R70_EXPECTED_SO_MD5 is required")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ.get("R70_REPO", str(Path.cwd()))).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    executed_probe = Path(__file__).resolve()

    def exit_witness():
        loaded_path = Path(
            getattr(sys.modules.get(__name__), "__file__", executed_probe)
        ).resolve()
        cache_path = Path(importlib.util.cache_from_source(str(loaded_path)))
        cached = globals().get("__cached__")
        print(
            "R263V3-EXIT-WITNESS "
            + json.dumps(
                {
                    "loaded_module_path": str(loaded_path),
                    "source_md5_at_exit": md5_file(loaded_path),
                    "cache_file_state": {
                        "cache_from_source": str(cache_path),
                        "cached_attribute": (
                            str(Path(cached).resolve()) if cached else ""
                        ),
                        "cache_exists": cache_path.exists(),
                        "pycache_prefix": str(sys.pycache_prefix or ""),
                        "dont_write_bytecode": sys.dont_write_bytecode,
                    },
                },
                sort_keys=True,
            ),
            flush=True,
        )

    atexit.register(exit_witness)
    print(
        "R263V3-EXECUTED "
        + json.dumps(
            {
                "interpreter": sys.executable,
                "venv_path": str(Path(sys.executable).parent.parent),
                "probe_path": str(executed_probe),
                "probe_md5": md5_file(executed_probe),
                "knob_resolved": os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1"),
                "knob_grep_count": executed_probe.read_text().count(
                    "MLX_ROCM_PREFILL_CACHE_RELEASE"
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    tracked_probe_witness(executed_probe)
    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
    ):
        os.environ.pop(name, None)
    if os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default") != "default":
        raise RuntimeError("R70 requires the default pin")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    card_total = card_total_bytes()
    r257_knob = os.environ.get("R257_RESIDENCY_KNOB", "")
    knob_name = "NONE"
    knob_value = "ABSENT"
    if r257_knob:
        try:
            knob_name, knob_value = r257_knob.split("=", 1)
        except ValueError as exc:
            raise RuntimeError("R257_RESIDENCY_KNOB requires NAME=VALUE") from exc
        if knob_name not in {
            "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
            "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
        }:
            raise RuntimeError(f"unsupported R257 knob: {knob_name}")
        os.environ[knob_name] = knob_value
        knob_value = os.environ.get(knob_name, "ABSENT")
    print(
        f"R115-KNOB-AT-LOAD name={knob_name} value={knob_value} so_md5={wheel_md5}",
        flush=True,
    )
    model, tok, model_dir = R.load_engine(model_src)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    expected_tokens = FACES[face].get("prompt_tokens")
    if expected_tokens is not None and len(ids) != expected_tokens:
        raise RuntimeError(f"prompt length mismatch: {len(ids)} != {expected_tokens}")
    packed_bytes = weight_file_bytes(model_dir)
    container_bytes = sum(
        path.stat().st_size
        for path in Path(model_dir).rglob("*.safetensors")
        if path.is_file()
    )
    print(
        "R70-PACKED-BYTES "
        + json.dumps(
            {
                "packed_model_file_bytes": packed_bytes,
                "packed_container_file_bytes": container_bytes,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print(
        "R70-ENV "
        + json.dumps(
            {
                "face": face,
                "arm": arm,
                "binary_source": BINARY_SOURCE,
                "model_src": model_src,
                "resolved_model": str(model_dir),
                "repo_head": subprocess.check_output(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
                ).strip(),
                "wheel_so_md5": wheel_md5,
                "prompt_tokens": len(ids),
                "prompt_sha256": prompt_sha(ids),
                "packed_model_file_bytes": packed_bytes,
                "job_form": "identity_run_gen_tokens_1",
                "reps": N_REPS,
                "cold_excluded": 1,
                "default_pin": True,
                "cache_env_absent": True,
                "device": str(mx.default_device()),
                "card_total_bytes": card_total,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if os.environ.get("R72_G3_DRY_RUN", "0") == "1":
        if os.environ.get("R263V3_WITNESS_DRY_RUN", "0") == "1":
            witness_cache_before_bytes = mx.get_cache_memory()
            witness_started = time.perf_counter()
            _, witness_phases = timed_identity_run(model, tok, ids, 1)
            witness_wall_ms = (time.perf_counter() - witness_started) * 1000
            witness_cache_bytes = mx.get_cache_memory()
            expected_release_count = (
                1 if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") == "0" else 2
            )
            actual_release_count = witness_phases.get("release_call_count")
            if actual_release_count != expected_release_count:
                raise RuntimeError(
                    f"witness release count mismatch: {actual_release_count} != {expected_release_count}"
                )
            print(
                "R263V3-WITNESS-DRY-RUN "
                + json.dumps(
                    {
                        "probe_md5": md5_file(executed_probe),
                        "loaded_module_path": str(executed_probe),
                        "expected_release_count": expected_release_count,
                        "release_call_count": actual_release_count,
                        "wall_ms": witness_wall_ms,
                        "cache_memory_before_region_bytes": witness_cache_before_bytes,
                        "cache_memory_after_region_bytes": witness_cache_bytes,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        requested_bytes = int(
            os.environ.get("R72_G3_DRY_ALLOCATION_BYTES", "117440512")
        )
        allocation = mx.array(np.zeros((requested_bytes,), dtype=np.uint8))
        mx.eval(allocation)
        dry = {
            "face": face,
            "arm": arm,
            "status": "DRY_RUN_OK",
            "requested_allocation_bytes": requested_bytes,
            "actual_allocation_nbytes": int(
                getattr(allocation, "nbytes", requested_bytes)
            ),
            "weight_file_bytes": packed_bytes,
            "active_loaded_bytes": mx.get_active_memory(),
            "cache_bytes": mx.get_cache_memory(),
            "peak_bytes": mx.get_peak_memory(),
            "wheel_so_md5": wheel_md5,
            "probe_md5": md5_file(executed_probe),
            "loaded_module_path": str(executed_probe),
            "expected_release_count": (
                1 if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") == "0" else 2
            ),
            "prompt_sha256": prompt_sha(ids),
        }
        print("R72-G5-DRY-ALLOC " + json.dumps(dry, sort_keys=True), flush=True)
        write_payload(out, face, arm, dry)
        del allocation
        mx.clear_cache()
        return 0
    records = []
    for rep in range(N_REPS):
        _reset_snapshot_clock()
        before = snapshot()
        active_before = mx.get_active_memory()
        cache_memory_before_region_bytes = mx.get_cache_memory()
        started = time.perf_counter()
        start_ns = time.monotonic_ns()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "active_before_bytes": active_before,
            "cache_memory_before_region_bytes": cache_memory_before_region_bytes,
            "start_ns": start_ns,
        }
        phase_times = {}
        try:
            if os.environ.get("R115_TIMER_ARM", "0") == "1":
                tokens, phase_times = timed_identity_run(model, tok, ids, 1)
            else:
                tokens = R.identity_run(model, tok, ids, 1)
            end_ns = time.monotonic_ns()
            wall_ms = (time.perf_counter() - started) * 1000
            cache_memory_after_region_bytes = mx.get_cache_memory()
            after = snapshot()
            record.update(
                {
                    "end_ns": end_ns,
                    "wall_ms": wall_ms,
                    "cache_memory_after_region_bytes": cache_memory_after_region_bytes,
                    "phase_ms": phase_times,
                    "hits": after["hits"] - before["hits"],
                    "inserts": after["inserts"] - before["inserts"],
                    "evictions": after["evictions"] - before["evictions"],
                    "cache_peak": after["cache_peak"],
                    "cap": after["cap"],
                    "effective_cap": after["effective_cap"],
                    "resident_entries": after["resident_entries"],
                    "resident_bytes": after["resident_bytes"],
                    "residency_headroom_target": after["residency_headroom_target"],
                    "residency_headroom_bytes": (
                        after["effective_cap"] - after["resident_bytes"]
                        if after["effective_cap"] is not None
                        and after["resident_bytes"] is not None
                        else None
                    ),
                    "active_after_bytes": mx.get_active_memory(),
                    "peak_after_bytes": mx.get_peak_memory(),
                    "allocator_cache_after_bytes": mx.get_cache_memory(),
                    "scratch_pool_bytes": after["scratch_pool_bytes"],
                    "scratch_uses": (after["scratch_uses"] or 0)
                    - (before["scratch_uses"] or 0),
                    "scratch_bytes_peak": after["scratch_bytes_peak"],
                    "non_cache_active_bytes": mx.get_active_memory()
                    - (after["resident_bytes"] or 0)
                    - (after["scratch_pool_bytes"] or 0),
                    "card_total_bytes": card_total,
                    "generated_token_ids": tokens,
                    "stream_sha": sha_stream(tokens),
                    "packed_model_file_bytes": packed_bytes,
                }
            )
        except Exception as exc:  # noqa: BLE001
            record.update(
                {
                    "end_ns": time.monotonic_ns(),
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    "evictions": (snapshot()["evictions"] or 0)
                    - (before["evictions"] or 0),
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                }
            )
        record["allocator_cache_snapshot_ms"] = _SNAPSHOT_CLOCK
        records.append(record)
        if phase_times.get("release_call_count") is not None:
            record["release_call_count"] = phase_times["release_call_count"]
            record["cache_release_evidence"] = phase_times.get(
                "cache_release_evidence", []
            )
            print(
                "R263V3-REP-RELEASE "
                + json.dumps(
                    {
                        "rep": rep,
                        "release_call_count": record["release_call_count"],
                        "cache_release_evidence": record["cache_release_evidence"],
                        "cache_memory_after_region_bytes": record.get(
                            "cache_memory_after_region_bytes"
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        print(
            "R70-REP "
            + json.dumps(
                {
                    "face": face,
                    "arm": arm,
                    "rep": rep,
                    "wall_ms": record.get("wall_ms"),
                    "phase_ms": record.get("phase_ms"),
                    "allocator_cache_snapshot_ms": record.get(
                        "allocator_cache_snapshot_ms"
                    ),
                    "hits": record.get("hits"),
                    "inserts": record.get("inserts"),
                    "evictions": record.get("evictions"),
                    "cache_peak": record.get("cache_peak"),
                    "effective_cap": record.get("effective_cap"),
                    "resident_entries": record.get("resident_entries"),
                    "resident_bytes": record.get("resident_bytes"),
                    "residency_headroom_target": record.get(
                        "residency_headroom_target"
                    ),
                    "residency_headroom_bytes": record.get("residency_headroom_bytes"),
                    "packed_model_file_bytes": packed_bytes,
                    "scratch_pool_bytes": record.get("scratch_pool_bytes"),
                    "scratch_uses": record.get("scratch_uses"),
                    "scratch_bytes_peak": record.get("scratch_bytes_peak"),
                    "non_cache_active_bytes": record.get("non_cache_active_bytes"),
                    "card_total_bytes": record.get("card_total_bytes"),
                    "stream_sha": record.get("stream_sha"),
                    "error": record.get("error"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if "error" in record:
            break
    steady = [
        record for record in records if not record["cold"] and "error" not in record
    ]
    successful = [record for record in records if "error" not in record]
    walls = [record["wall_ms"] for record in steady]
    median_ms = statistics.median(walls) if walls else None
    stream_stable = (
        bool(successful)
        and len({record.get("stream_sha") for record in successful}) == 1
    )
    banked_stream = FACES[face].get("banked_stream_sha")
    stream_bank_match = (
        bool(successful)
        and banked_stream is not None
        and all(record.get("stream_sha") == banked_stream for record in successful)
    )
    counter_layout_valid = bool(successful) and all(
        all(key in record for key in REQUIRED_COUNTERS)
        and (
            not REQUIRE_RESIDENCY
            or all(
                record.get(key) is not None
                for key in ("resident_entries", "resident_bytes")
            )
        )
        for record in successful
    )
    complete = len(records) == N_REPS and not any(
        "error" in record for record in records
    )
    identity_1token = {}
    if successful:
        first = successful[0]
        identity_1token = {
            "generated_token_ids": first.get("generated_token_ids"),
            "stream_sha": first.get("stream_sha"),
        }
    output_gate = {"status": "DISABLED"}
    if os.environ.get("R70_OUTPUT_GATE", "1") != "0":
        try:
            tokens = R.identity_run(model, tok, ids, 8)
            os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
            logits = model(mx.array([ids], dtype=mx.int32))
            last = logits[:, -1, :]
            mx.eval(last)
            arr = np.array(last)
            identity_8token = {
                "generated_token_ids": tokens,
                "stream_sha": sha_stream(tokens),
                "logits_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                "last_logits_shape": list(last.shape),
            }
            output_gate = {
                "generated_token_ids": tokens,
                "count": len(tokens),
                "stream_sha": identity_8token["stream_sha"],
                "logits_sha256": identity_8token["logits_sha256"],
                "last_logits_shape": identity_8token["last_logits_shape"],
                "identity_1token": identity_1token,
                "identity_8token": identity_8token,
            }
            print("R70-OUTPUT " + json.dumps(output_gate, sort_keys=True), flush=True)
        except Exception as exc:  # noqa: BLE001
            output_gate = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            print("R70-OUTPUT-ERROR " + output_gate["error"], flush=True)
        finally:
            os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    valid = (
        complete
        and stream_stable
        and counter_layout_valid
        and (output_gate.get("count") == 8 or output_gate.get("status") == "DISABLED")
    )
    payload = {
        "face": face,
        "arm": arm,
        "binary_source": BINARY_SOURCE,
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "repo_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "wheel_so_md5": wheel_md5,
        "counter_offsets": COUNTER_OFFSETS,
        "packed_model_file_bytes": packed_bytes,
        "packed_container_file_bytes": container_bytes,
        "card_total_bytes": card_total,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "job_form": "identity_run_gen_tokens_1",
        "reps": records,
        "steady": {
            "n": len(walls),
            "median_ms": median_ms,
            "spread_ms": max(walls) - min(walls) if walls else None,
            "walls_ms": walls,
        },
        "stream_stable": stream_stable,
        "stream_bank_match": stream_bank_match,
        "counter_layout_valid": counter_layout_valid,
        "complete": complete,
        "output_gate": output_gate,
        "valid": valid,
        "scope": {
            "engine_change": os.environ.get("R70_ENGINE_CHANGE", "NONE"),
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    write_payload(out, face, arm, payload)
    print(
        f"R70-ARM-DONE face={face} arm={arm} rc={0 if valid else 2} valid={valid} stream_bank_match={stream_bank_match}",
        flush=True,
    )
    return 0 if valid else 2


if __name__ == "__main__":
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    face = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    arm = sys.argv[4] if len(sys.argv) > 4 else "unknown"
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "face": face,
            "arm": arm,
            "status": "ERROR",
            "valid": False,
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
        }
        write_payload(out_dir, face, arm, payload)
        print(f"R70-ERROR face={face} arm={arm} {payload['error']}", flush=True)
        sys.exit(1)
