#!/usr/bin/env python3
"""R70 one-face arm with route, residency, wall, and output records."""

import ctypes
import hashlib
import importlib.util
import inspect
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
GEN_TOKENS = int(os.environ.get("R70_GEN_TOKENS", "1"))
DECODE_MODE = os.environ.get("R446_DECODE", "0") == "1"
DIRECT_DECODE = os.environ.get("R454_DIRECT_DECODE", "0") == "1"
GATE8B = os.environ.get("R454_G8B", "0") == "1"
if GEN_TOKENS < 0:
    raise RuntimeError("R70_GEN_TOKENS must be non-negative")
FACES = {
    "llama32-3b": {
        "prompt_tokens": 1022,
    },
    "phi4-mini": {
        "prompt_tokens": 978,
        "prompt_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
        "banked_stream_sha": "3cb65cad26f0a517",
    },
    "mistral-7b": {
        "prompt_tokens": 1079,
        "prompt_sha256": "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e",
        "banked_stream_sha": "48af26beb80f0b14",
    },
    "llama31-8b": {
        "prompt_tokens": 1022,
    },
    "gemma-4-e4b": {
        "prompt_tokens": 982,
    },
    "qwen35-4b": {
        "prompt_tokens": 1005,
    },
    "nemotron-e4b": {
        "prompt_tokens": 982,
    },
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


def _module_file(module_name):
    spec = importlib.util.find_spec(module_name)
    if spec is None or not spec.origin:
        return None
    path = Path(spec.origin).resolve()
    return path if path.is_file() else None


def library_stamp(model):
    files = {}
    generate = _module_file("mlx_lm.generate")
    if generate is not None:
        files["generate.py"] = generate
    try:
        resolved_model = Path(inspect.getfile(type(model))).resolve()
    except (OSError, TypeError):
        resolved_model = _module_file(type(model).__module__)
    if resolved_model is not None and resolved_model.is_file():
        files["resolved_model.py"] = resolved_model
    for module_name in ("mlx_lm.models.gated_delta", "mlx_lm.models.qwen3_5"):
        path = _module_file(module_name)
        if path is not None:
            files[module_name] = path
    stamps = {
        label: {"path": str(path), "md5": md5_file(path)}
        for label, path in sorted(files.items())
    }
    missing = [
        label for label in ("generate.py", "resolved_model.py") if label not in stamps
    ]
    return {
        "status": "UNPROVEN" if missing else "PROVEN",
        "files": stamps,
        "missing": missing,
    }


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


def so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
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
    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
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
    model, tok, model_dir = R.load_engine(model_src)
    library_provenance = library_stamp(model)
    required_env_knobs = (
        "MLX_ROCM_PREFILL_CACHE_RELEASE",
        "MLX_GDN_FUSE_MODEL",
        "PYTHONPATH",
        "R70_EXPECTED_SO_MD5",
        "R70_OUTPUT_GATE",
        "MLX_ROCM_PACKED_WORD_OUTPUT",
        "MLX_ROCM_F32_LOGITS",
    )
    env_knob_names = set(os.environ) | set(required_env_knobs)
    env_knobs = {name: os.environ.get(name) for name in sorted(env_knob_names)}
    missing_env_knobs = [name for name in required_env_knobs if name not in os.environ]
    instrument_provenance = {
        "status": (
            "PROVEN"
            if library_provenance["status"] == "PROVEN" and not missing_env_knobs
            else "UNPROVEN"
        ),
        "library": library_provenance,
        "env_knobs": env_knobs,
        "missing_env_knobs": missing_env_knobs,
    }
    print("R442-LIBRARY " + json.dumps(library_provenance, sort_keys=True), flush=True)
    print("R442-ENV-KNOBS " + json.dumps(env_knobs, sort_keys=True), flush=True)
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    prompt_override = os.environ.get("R140_PROMPT_JSON") or os.environ.get(
        "R141_PROMPT_JSON"
    )
    if prompt_override:
        prompt_payload = json.loads(Path(prompt_override).read_text())
        ids = prompt_payload["ids"]
        if len(ids) != prompt_payload["prompt_tokens"]:
            raise RuntimeError("prompt override count mismatch")
        if prompt_sha(ids) != prompt_payload["prompt_sha256"]:
            raise RuntimeError("prompt override hash mismatch")
    expected_tokens = FACES[face].get("prompt_tokens")
    if expected_tokens is not None and len(ids) != expected_tokens:
        raise RuntimeError(f"prompt length mismatch: {len(ids)} != {expected_tokens}")
    expected_prompt_sha = FACES[face].get("prompt_sha256")
    if expected_prompt_sha is not None and prompt_sha(ids) != expected_prompt_sha:
        raise RuntimeError(
            f"prompt sha mismatch: {prompt_sha(ids)} != {expected_prompt_sha}"
        )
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
                "job_form": f"identity_run_gen_tokens_{GEN_TOKENS}",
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
            "prompt_sha256": prompt_sha(ids),
        }
        print("R72-G5-DRY-ALLOC " + json.dumps(dry, sort_keys=True), flush=True)
        write_payload(out, face, arm, dry)
        del allocation
        mx.clear_cache()
        return 0
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        started = time.perf_counter()
        start_ns = time.monotonic_ns()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "active_before_bytes": active_before,
            "start_ns": start_ns,
        }
        try:
            prefill_started = time.perf_counter()
            if DECODE_MODE:
                R.identity_run(model, tok, ids, 1)
            else:
                tokens = R.identity_run(model, tok, ids, GEN_TOKENS)
            prefill_wall_ms = (time.perf_counter() - prefill_started) * 1000
            full_started = time.perf_counter()
            if GEN_TOKENS > 1 or DECODE_MODE:
                tokens = R.identity_run(model, tok, ids, GEN_TOKENS)
            full_wall_ms = (
                (time.perf_counter() - full_started) * 1000
                if GEN_TOKENS > 1 or DECODE_MODE
                else prefill_wall_ms
            )
            after = snapshot()
            record.update(
                {
                    "end_ns": time.monotonic_ns(),
                    "wall_ms": full_wall_ms,
                    "prompt_sha256": prompt_sha(ids),
                    "prompt_tokens": len(ids),
                    "prefill_wall_ms": prefill_wall_ms,
                    "full_wall_ms": full_wall_ms,
                    "decode_wall_ms": full_wall_ms - prefill_wall_ms,
                    "decode_tok_s": (
                        1000 * (GEN_TOKENS - 1) / (full_wall_ms - prefill_wall_ms)
                        if GEN_TOKENS > 1 and full_wall_ms > prefill_wall_ms
                        else None
                    ),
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
            if DIRECT_DECODE:
                from mlx_lm.generate import make_prompt_cache

                direct_cache = make_prompt_cache(model, max_kv_size=None)
                direct_logits = model(mx.array([ids]), cache=direct_cache)
                mx.eval(direct_logits)
                direct_cur = int(mx.argmax(direct_logits[0, -1]))
                direct_stream = [direct_cur]
                direct_started = time.perf_counter()
                for _ in range(GEN_TOKENS - 1):
                    direct_logits = model(mx.array([[direct_cur]]), cache=direct_cache)
                    mx.eval(direct_logits)
                    direct_cur = int(mx.argmax(mx.squeeze(direct_logits)))
                    direct_stream.append(direct_cur)
                direct_wall_ms = (time.perf_counter() - direct_started) * 1000
                record["direct_decode_wall_ms"] = direct_wall_ms
                record["direct_decode_tok_s"] = (
                    1000 * (GEN_TOKENS - 1) / direct_wall_ms
                    if direct_wall_ms > 0
                    else None
                )
                record["direct_stream_sha"] = sha_stream(direct_stream)
                record["direct_generated_token_ids"] = direct_stream
                record["subtracted_decode_wall_ms"] = record.get("decode_wall_ms")
                record["direct_minus_subtracted_ms"] = direct_wall_ms - record.get(
                    "decode_wall_ms", 0
                )
                if GATE8B:
                    from mlx_lm.generate import generate_step

                    db_cache = make_prompt_cache(model, max_kv_size=None)
                    db_prompt = mx.array(list(ids), dtype=mx.int32)
                    db_step = generate_step(
                        db_prompt, model, max_tokens=GEN_TOKENS, prompt_cache=db_cache
                    )
                    first_token, _ = next(db_step)
                    db_stream = [int(first_token)]
                    db_started = time.perf_counter()
                    for _ in range(GEN_TOKENS - 1):
                        token, _ = next(db_step)
                        db_stream.append(int(token))
                    db_wall_ms = (time.perf_counter() - db_started) * 1000
                    record["board_direct_decode_wall_ms"] = db_wall_ms
                    record["board_direct_decode_tok_s"] = (
                        1000 * (GEN_TOKENS - 1) / db_wall_ms if db_wall_ms > 0 else None
                    )
                    record["board_direct_stream_sha"] = sha_stream(db_stream)
                    record["board_direct_generated_token_ids"] = db_stream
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
        records.append(record)
        # R451a keeps one summary result file per process; per-rep rows stay in the log.
        print(
            "R70-REP "
            + json.dumps(
                {
                    "face": face,
                    "arm": arm,
                    "rep": rep,
                    "wall_ms": record.get("wall_ms"),
                    "prompt_sha256": record.get("prompt_sha256"),
                    "prompt_tokens": record.get("prompt_tokens"),
                    "prefill_wall_ms": record.get("prefill_wall_ms"),
                    "full_wall_ms": record.get("full_wall_ms"),
                    "decode_wall_ms": record.get("decode_wall_ms"),
                    "decode_tok_s": record.get("decode_tok_s"),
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
    wall_key = "decode_wall_ms" if DECODE_MODE else "prefill_wall_ms"
    walls = [record.get(wall_key, record["wall_ms"]) for record in steady]
    full_walls = [record.get("full_wall_ms", record["wall_ms"]) for record in steady]
    decode_walls = [
        record.get("decode_wall_ms")
        for record in steady
        if record.get("decode_wall_ms") is not None
    ]
    direct_walls = [
        record.get("direct_decode_wall_ms")
        for record in steady
        if record.get("direct_decode_wall_ms") is not None
    ]
    median_ms = statistics.median(walls) if walls else None
    median_full_ms = statistics.median(full_walls) if full_walls else None
    median_decode_ms = statistics.median(decode_walls) if decode_walls else None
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
            arr = np.array(last.astype(mx.float32))
            identity_8token = {
                "generated_token_ids": tokens,
                "stream_sha": sha_stream(tokens),
                "logits_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                "last_logits_shape": list(last.shape),
                "logits_dtype": str(last.dtype),
                "logits_hash_dtype": "float32",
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
        and instrument_provenance["status"] == "PROVEN"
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
        "instrument_provenance": instrument_provenance,
        "decode_mode": DECODE_MODE,
        "gate8b": GATE8B,
        "counter_offsets": COUNTER_OFFSETS,
        "packed_model_file_bytes": packed_bytes,
        "packed_container_file_bytes": container_bytes,
        "card_total_bytes": card_total,
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "job_form": f"identity_run_gen_tokens_{GEN_TOKENS}",
        "reps": records,
        "steady": {
            "n": len(walls),
            "median_ms": median_ms,
            "spread_ms": max(walls) - min(walls) if walls else None,
            "walls_ms": walls,
            "full_walls_ms": full_walls,
            "decode_walls_ms": decode_walls,
            "direct_decode_walls_ms": direct_walls,
            "median_direct_decode_ms": (
                statistics.median(direct_walls) if direct_walls else None
            ),
            "direct_decode_tok_s": (
                (GEN_TOKENS - 1) / statistics.median(direct_walls) * 1000
                if direct_walls and statistics.median(direct_walls)
                else None
            ),
            "median_full_ms": median_full_ms,
            "median_decode_ms": median_decode_ms,
            "decode_tok_s": (
                (GEN_TOKENS - 1) / median_decode_ms * 1000 if median_decode_ms else None
            ),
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
