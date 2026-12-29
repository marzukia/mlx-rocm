#!/usr/bin/env python3
"""R54 one-face, one-arm wall and counter probe."""

import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

EXPECTED_SO_MD5 = os.environ.get(
    "R63_EXPECTED_SO_MD5", "7f741814096164ab1883328c11882965"
)
BINARY_SOURCE = os.environ.get("R63_BINARY_SOURCE", "unknown")
N_REPS = 10
FACES = {
    "phi4-mini": {
        "prompt_tokens": 978,
        "accepted_ms": 155.2205,
        "band_ms": 5.45,
    },
    "mistral-7b": {
        "prompt_tokens": 1079,
        "accepted_ms": 328.681010985747,
        "bank_min_ms": 295.2225049957633,
        "bank_max_ms": 362.35532397404313,
        "bank_evictions": 219,
    },
}
COUNTER_SYMBOLS = {
    "hits": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.0",
    "inserts": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.3",
    "evictions": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.6",
    "cache_peak": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.11",
    "cap": "_ZZN3mlx4core12_GLOBAL__N_122dequant_cache_countersEvE1c.12",
    "effective_cap": "mlx::core::(anonymous namespace)::dequant_cache_effective_cap()::c",
}


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        if len(parts) == 3:
            try:
                address = int(parts[0], 16)
            except ValueError:
                continue
            symbols[parts[2]] = address
    missing = [
        name for name, symbol in COUNTER_SYMBOLS.items() if symbol not in symbols
    ]
    if missing:
        raise RuntimeError(f"counter symbols missing: {missing}")
    return {name: symbols[symbol] for name, symbol in COUNTER_SYMBOLS.items()}


COUNTER_OFFSETS = load_counter_offsets()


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
        path.stat().st_size
        for path in Path(model_dir).rglob("*.safetensors")
        if path.is_file()
    )


def write_payload(out, face, arm, payload):
    path = out / f"{face}-{arm}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def main():
    if (
        len(sys.argv) != 5
        or sys.argv[1] not in FACES
        or sys.argv[4] not in {"unprofiled", "profiled"}
    ):
        raise SystemExit(
            "usage: r54_probe.py FACE MODEL_SRC OUT_DIR unprofiled|profiled"
        )
    face, model_src, out_dir, arm = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(
        os.environ.get("R54_REPO", str(Path(__file__).resolve().parents[3]))
    ).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))

    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_LAST_POS_DEBUG",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
    ):
        os.environ.pop(name, None)
    if os.environ.get("MLX_ROCM_DEQUANT_F32_PIN", "default") != "default":
        raise RuntimeError("R54 requires the default pin")
    wheel_md5 = md5_file(so_path())
    if wheel_md5 != EXPECTED_SO_MD5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5}")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(model_src)
    if len(model.layers) != 32 or model.model.num_hidden_layers != 32:
        raise RuntimeError("R54 requires the full 32-layer model")
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    expected_tokens = FACES[face]["prompt_tokens"]
    if len(ids) != expected_tokens:
        raise RuntimeError(f"prompt length mismatch: {len(ids)} != {expected_tokens}")
    print(
        "R54-ENV "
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
                "job_form": "identity_run_gen_tokens_1",
                "reps": N_REPS,
                "cold_excluded": 1,
                "default_pin": True,
                "device": str(mx.default_device()),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if os.environ.get("R54_DRY_RUN") == "1":
        requested_bytes = int(os.environ.get("R54_DRY_ALLOCATION_BYTES", "117440512"))
        allocation = mx.array(
            __import__("numpy").zeros(
                (requested_bytes,), dtype=__import__("numpy").uint8
            )
        )
        mx.eval(allocation)
        dry = {
            "face": face,
            "arm": arm,
            "status": "DRY_RUN_OK",
            "requested_allocation_bytes": requested_bytes,
            "actual_allocation_nbytes": int(
                getattr(allocation, "nbytes", requested_bytes)
            ),
            "weight_file_bytes": weight_file_bytes(model_dir),
            "active_loaded_bytes": mx.get_active_memory(),
            "cache_bytes": mx.get_cache_memory(),
            "peak_bytes": mx.get_peak_memory(),
            "wheel_so_md5": wheel_md5,
            "prompt_sha256": prompt_sha(ids),
        }
        print("R54-DRY-ALLOC " + json.dumps(dry, sort_keys=True), flush=True)
        (out / f"{face}-{arm}-dry.json").write_text(json.dumps(dry, indent=2) + "\n")
        del allocation
        mx.clear_cache()
        return 0
    records = []
    for rep in range(N_REPS):
        before = snapshot()
        active_before = mx.get_active_memory()
        start_ns = time.monotonic_ns()
        started = time.perf_counter()
        record = {
            "rep": rep,
            "cold": rep == 0,
            "start_ns": start_ns,
            "active_before_bytes": active_before,
        }
        try:
            tokens = R.identity_run(model, tok, ids, 1)
            end_ns = time.monotonic_ns()
            after = snapshot()
            record.update(
                {
                    "end_ns": end_ns,
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    "hits": after["hits"] - before["hits"],
                    "inserts": after["inserts"] - before["inserts"],
                    "evictions": after["evictions"] - before["evictions"],
                    "cache_peak": after["cache_peak"],
                    "cap": after["cap"],
                    "effective_cap": after["effective_cap"],
                    "active_after_bytes": mx.get_active_memory(),
                    "peak_after_bytes": mx.get_peak_memory(),
                    "cache_after_bytes": mx.get_cache_memory(),
                    "generated_token_ids": tokens,
                    "stream_sha": sha_stream(tokens),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record.update(
                {
                    "end_ns": time.monotonic_ns(),
                    "wall_ms": (time.perf_counter() - started) * 1000,
                    "evictions": snapshot()["evictions"] - before["evictions"],
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                }
            )
        records.append(record)
        print(
            "R54-REP "
            + json.dumps(
                {
                    "face": face,
                    "arm": arm,
                    "rep": rep,
                    "wall_ms": record.get("wall_ms"),
                    "hits": record.get("hits"),
                    "inserts": record.get("inserts"),
                    "evictions": record.get("evictions"),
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
    counter_layout_valid = bool(successful) and all(
        all(
            key in record
            for key in (
                "hits",
                "inserts",
                "evictions",
                "cache_peak",
                "cap",
                "effective_cap",
            )
        )
        for record in successful
    )
    churned = any(record.get("evictions", 0) for record in records)
    complete = len(records) == N_REPS and not any(
        "error" in record for record in records
    )
    wall_gate = {"status": "NOT_APPLICABLE_PROFILED_ARM", "pass": True}
    record_only = os.environ.get("R54_WALL_GATE_MODE") == "record_only"
    if arm == "unprofiled" and not record_only:
        config = FACES[face]
        if not complete or len(steady) != N_REPS - 1 or median_ms is None:
            wall_gate = {
                "status": "FAIL",
                "reason": "INCOMPLETE_UNPROFILED_ARM",
                "pass": False,
            }
        elif face == "phi4-mini":
            delta = median_ms - config["accepted_ms"]
            warm_path = all(record.get("hits", 0) > 0 for record in steady)
            passed = abs(delta) <= config["band_ms"] and warm_path
            wall_gate = {
                "status": "PASS" if passed else "FAIL",
                "reason": "PHI4_WALL_OR_WARM_PATH_GATE" if not passed else None,
                "pass": passed,
                "accepted_ms": config["accepted_ms"],
                "band_ms": config["band_ms"],
                "median_ms": median_ms,
                "delta_ms": delta,
                "warm_path": warm_path,
            }
        else:
            delta = median_ms - config["accepted_ms"]
            in_bank_envelope = (
                config["bank_min_ms"] <= median_ms <= config["bank_max_ms"]
            )
            churn_ok = all(
                record.get("evictions") == config["bank_evictions"] for record in steady
            )
            passed = in_bank_envelope and churn_ok
            reason = None
            if not in_bank_envelope:
                reason = "MISTRAL_WALL_OUTSIDE_BANK_ENVELOPE"
            elif not churn_ok:
                reason = "MISTRAL_CHURN_COUNTER_MISMATCH"
            wall_gate = {
                "status": "PASS" if passed else "FAIL",
                "reason": reason,
                "pass": passed,
                "accepted_ms": config["accepted_ms"],
                "bank_min_ms": config["bank_min_ms"],
                "bank_max_ms": config["bank_max_ms"],
                "median_ms": median_ms,
                "delta_ms": delta,
                "churn_state_label": True,
                "bank_evictions_per_rep": config["bank_evictions"],
                "churn_counter_match": churn_ok,
            }
    if arm == "unprofiled" and record_only:
        wall_gate = {"status": "RECORD_ONLY_R57", "pass": True, "median_ms": median_ms}
    valid = complete and stream_stable and counter_layout_valid and wall_gate["pass"]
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
        "weight_file_bytes": weight_file_bytes(model_dir),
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
        "churned": churned,
        "churn_state_label": True,
        "stream_stable": stream_stable,
        "counter_layout_valid": counter_layout_valid,
        "complete": complete,
        "valid": valid,
        "wall_gate": wall_gate,
        "scope": {
            "engine_change": os.environ.get("R63_ENGINE_CHANGE", "NONE"),
            "answer_key_change": "NONE",
            "pr": "NONE",
            "merge": "NONE",
        },
    }
    write_payload(out, face, arm, payload)
    print(
        f"R54-ARM-DONE face={face} arm={arm} rc={0 if valid else 2} valid={valid}",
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
        print(f"R54-ERROR face={face} arm={arm} {payload['error']}", flush=True)
        sys.exit(1)
