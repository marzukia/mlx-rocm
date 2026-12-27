#!/usr/bin/env python3
"""Capture paired-path top-2 scores at the registered Gate 11 divergences."""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

REPEATS = 2
ZERO_SPREAD_GUARD = 1e-12
EXPECTED_HEAD = "5708a0027ab31b2afe987d608d0153f8447451f5"
FACES = {
    "gemma-4-e4b": {
        "divergence_index": 110,
        "window": 512,
        "prompt_tokens": 982,
        "prompt_sha256": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
        "expected_graded_sha": "aeb5a5de4dd6b762",
        "expected_fast_sha": "5f937d2cbbf616a7",
        "expected_graded_token": 3756,
        "expected_fast_token": 5663,
    },
    "nemotron-e4b": {
        "divergence_index": 11,
        "window": 512,
        "prompt_tokens": 982,
        "prompt_sha256": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
        "expected_graded_sha": "fe50ed9fd0a14430",
        "expected_fast_sha": "102b6fdd558e5c1a",
        "expected_graded_token": 1816,
        "expected_fast_token": 2864,
    },
    "qwen35-4b": {
        "divergence_index": 20,
        "window": 512,
        "prompt_tokens": 1005,
        "prompt_sha256": "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6",
        "expected_graded_sha": "05add9c36cec79f8",
        "expected_fast_sha": "888184f8ef357ff5",
        "expected_graded_token": 6365,
        "expected_fast_token": 2716,
    },
    "llama32-3b": {
        "divergence_index": 384,
        "window": 475,
        "prompt_tokens": 1022,
        "prompt_sha256": "913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18",
        "expected_graded_sha": "ab186950fecfc830",
        "expected_fast_sha": "e89829773fe70ce8",
        "expected_graded_token": 279,
        "expected_fast_token": 264,
    },
}


class NoLogitsAccess(Exception):
    pass


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def top2(logits):
    mx.eval(logits)
    values = np.array(logits.astype(mx.float32)).reshape(-1)
    if values.size < 2:
        raise NoLogitsAccess("fewer than two logits")
    indices = np.argpartition(values, -2)[-2:]
    indices = sorted(indices, key=lambda index: float(values[index]), reverse=True)
    scores = [float(values[index]) for index in indices]
    return {
        "token_ids": [int(index) for index in indices],
        "scores": scores,
        "margin": abs(scores[0] - scores[1]),
        "dtype": "float32",
    }


def evaluate(records):
    if not records or any(
        record.get("status") == "NO_LOGITS_ACCESS" for record in records
    ):
        return {"verdict": "NO_LOGITS_ACCESS", "reason": "scores_unreachable"}
    if len(records) != REPEATS or any(record.get("error") for record in records):
        return {"verdict": "NEAR_TIE_REFUTED", "reason": "incomplete_repeats"}
    paths = {path: [record[path] for record in records] for path in ("graded", "fast")}
    margins = {
        path: [item["top2"]["margin"] for item in items]
        for path, items in paths.items()
    }
    spreads = {path: max(values) - min(values) for path, values in margins.items()}
    tested_spreads = {
        path: max(value, ZERO_SPREAD_GUARD) for path, value in spreads.items()
    }
    pair_sets = [
        set(item["top2"]["token_ids"]) for items in paths.values() for item in items
    ]
    pair_match = all(pair == pair_sets[0] for pair in pair_sets)
    chosen_different = all(
        graded["chosen_token"] != fast["chosen_token"]
        for graded, fast in zip(paths["graded"], paths["fast"])
    )
    chosen_from_pair = all(
        item["chosen_token"] in item["top2"]["token_ids"]
        for items in paths.values()
        for item in items
    )
    median_margins = {
        path: statistics.median(values) for path, values in margins.items()
    }
    near_tie = all(median_margins[path] < tested_spreads[path] for path in paths)
    confirmed = pair_match and chosen_different and chosen_from_pair and near_tie
    reasons = []
    if not pair_match:
        reasons.append("top2_pair_mismatch")
    if not chosen_different:
        reasons.append("paths_choose_same_word")
    if not chosen_from_pair:
        reasons.append("chosen_word_outside_top2")
    if not near_tie:
        reasons.append("margin_not_below_own_spread")
    return {
        "verdict": "NEAR_TIE_CONFIRMED" if confirmed else "NEAR_TIE_REFUTED",
        "reason": "near_tie_at_argmax" if confirmed else "+".join(reasons),
        "margins": margins,
        "median_margins": median_margins,
        "run_to_run_spreads": spreads,
        "tested_spreads": tested_spreads,
        "top2_pair_match": pair_match,
        "chosen_tokens_differ": chosen_different,
        "chosen_from_top2": chosen_from_pair,
        "margin_below_own_spread": near_tie,
    }


def graded_run(model, ids, window, divergence):
    from mlx_lm.generate import generate_step

    captures = []
    calls = [0]

    def capture(_tokens, logits):
        step = calls[0]
        calls[0] += 1
        if step == divergence:
            captures.append(top2(logits))
        return logits

    started = time.perf_counter()
    prompt = mx.array(list(ids), dtype=mx.int32)
    tokens = [
        int(token)
        for token, _logprobs in generate_step(
            prompt, model, max_tokens=window, logits_processors=[capture]
        )
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000
    if len(captures) != 1:
        raise NoLogitsAccess("GRADED divergence logits not captured")
    return {
        "token_ids": tokens,
        "stream_sha": stream_sha(tokens),
        "wall_ms": elapsed_ms,
        "top2": captures[0],
        "chosen_token": tokens[divergence],
        "step_index": divergence,
    }


def fast_run(model, ids, window, divergence):
    from mlx_lm.generate import make_prompt_cache

    started = time.perf_counter()
    cache = make_prompt_cache(model, max_kv_size=None)
    # Match generate_step's final-token prefill boundary.
    if len(ids) > 1:
        logits = model(mx.array([ids[:-1]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(mx.array([ids[-1:]], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    if divergence == 0:
        captured = top2(logits)
    else:
        captured = None
    current = int(mx.argmax(logits[0, -1]))
    tokens = [current]
    for step in range(1, window):
        logits = model(mx.array([[current]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        if step == divergence:
            captured = top2(logits)
        current = int(mx.argmax(mx.squeeze(logits)))
        tokens.append(current)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if captured is None:
        raise NoLogitsAccess("FAST divergence logits not captured")
    return {
        "token_ids": tokens,
        "stream_sha": stream_sha(tokens),
        "wall_ms": elapsed_ms,
        "top2": captured,
        "chosen_token": tokens[divergence],
        "step_index": divergence,
    }


def engine_digests(repo):
    paths = {
        "wheel_md5": repo / "python/mlx/lib/libmlx.so",
        "harness_md5": repo / "harness/f32_logits.py",
        "engine_md5": repo / "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
        "qmm_md5": repo / "mlx/backend/rocm/quantized/qmm.hip",
    }
    return {name: md5_file(path) for name, path in paths.items()}


def check_provenance(repo, provenance_path, control_path):
    provenance = json.loads(Path(provenance_path).read_text())
    control = json.loads(Path(control_path).read_text())
    expected = provenance["engine"]
    actual = engine_digests(repo)
    actual["repo_head"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    control_board = control["board"]
    checks = {
        "repo_head": actual["repo_head"]
        == expected["repo_head"]
        == control_board["head"],
        "wheel_md5": actual["wheel_md5"]
        == expected["wheel_md5"]
        == control_board["wheel_md5"],
        "harness_md5": actual["harness_md5"]
        == expected["harness_md5"]
        == control_board["harness_md5"],
        "engine_md5": actual["engine_md5"] == expected["engine_md5"],
        "qmm_md5": actual["qmm_md5"] == expected["qmm_md5"],
        "packed_word_output": provenance["packed_word_output"] == "0",
        "recipe_index": provenance["recipe_index"] == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(
            "ABORT_WHEEL_MISMATCH "
            + json.dumps({"checks": checks, "actual": actual}, sort_keys=True)
        )
    return provenance, control, actual, checks


def main():
    if len(sys.argv) != 6 or sys.argv[1] not in FACES:
        raise SystemExit(
            "usage: r454_g11_probe.py FACE MODEL_SRC OUT_DIR PROVENANCE CONTROL"
        )
    face, model_src, out_dir, provenance_path, control_path = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ.get("R454_G11_REPO", "/var/tmp/r446-main")).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo / "harness"))
    import run as R

    for name in (
        "MLX_ROCM_LAST_POS_LOGITS",
        "MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES",
        "MLX_ROCM_QMM_DEQUANT_CACHE_SIZE",
    ):
        os.environ.pop(name, None)
    provenance, _control, actual, checks = check_provenance(
        repo, provenance_path, control_path
    )
    expected = provenance["engine"]
    if os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT") != "0":
        raise RuntimeError("MLX_ROCM_PACKED_WORD_OUTPUT must be 0")
    for name in (
        "MLX_ROCM_GEMM_F32_SOLUTION_INDEX",
        "MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX",
    ):
        if os.environ.get(name) != "0":
            raise RuntimeError(f"{name} must be 0")
    wheel_path = Path(mx.__file__).resolve().parent / "lib/libmlx.so"
    loaded_wheel_md5 = md5_file(wheel_path)
    if loaded_wheel_md5 != expected["wheel_md5"]:
        raise RuntimeError(f"ABORT_WHEEL_MISMATCH loaded wheel {loaded_wheel_md5}")
    mx.clear_cache()
    mx.set_default_device(mx.gpu)
    model, tok, model_dir = R.load_engine(model_src)
    config = FACES[face]
    text = (repo / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if (
        len(ids) != config["prompt_tokens"]
        or prompt_sha(ids) != config["prompt_sha256"]
    ):
        raise RuntimeError("prompt identity mismatch")
    records = []
    payload = {
        "face": face,
        "status": "RUNNING",
        "wheel_so_md5": loaded_wheel_md5,
        "engine": actual,
        "engine_checks": checks,
        "control_provenance": str(control_path),
        "repo_head": actual["repo_head"],
        "record_base": provenance["record_base"],
        "model_src": model_src,
        "resolved_model": str(model_dir),
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "divergence_index": config["divergence_index"],
        "window": config["window"],
        "repeats_per_path": REPEATS,
        "packed_word_output": "0",
        "recipe_index": 0,
        "records": records,
    }
    print(
        "GATE11_ENV "
        + json.dumps(
            {
                "face": face,
                "model_src": model_src,
                "resolved_model": str(model_dir),
                "repo_head": actual["repo_head"],
                "wheel_so_md5": loaded_wheel_md5,
                "prompt_sha256": prompt_sha(ids),
                "packed_word_output": "0",
                "recipe_index": 0,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        for repeat in range(REPEATS):
            graded = graded_run(
                model, ids, config["window"], config["divergence_index"]
            )
            fast = fast_run(model, ids, config["window"], config["divergence_index"])
            record = {
                "repeat": repeat,
                "graded": graded,
                "fast": fast,
                "stream_match": graded["token_ids"] == fast["token_ids"],
                "gate10_graded_match": graded["stream_sha"]
                == config["expected_graded_sha"],
                "gate10_fast_match": fast["stream_sha"] == config["expected_fast_sha"],
                "gate10_graded_divergence_token_match": graded["chosen_token"]
                == config["expected_graded_token"],
                "gate10_fast_divergence_token_match": fast["chosen_token"]
                == config["expected_fast_token"],
            }
            records.append(record)
            for path, item in (("graded", graded), ("fast", fast)):
                print(
                    "GATE11_TOP2 "
                    + json.dumps(
                        {
                            "face": face,
                            "path": path,
                            "repeat": repeat,
                            "step_index": config["divergence_index"],
                            "token_ids": item["top2"]["token_ids"],
                            "scores": item["top2"]["scores"],
                            "margin": item["top2"]["margin"],
                            "chosen_token": item["chosen_token"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            mx.clear_cache()
        evaluation = evaluate(records)
        payload["verdict"] = evaluation["verdict"]
        payload["verdict_reason"] = evaluation["reason"]
        payload["evaluation"] = evaluation
        payload["status"] = "COMPLETE"
        payload["gate10_stream_match"] = all(
            record["gate10_graded_match"] and record["gate10_fast_match"]
            for record in records
        )
        payload["current_stream_match"] = all(
            record["stream_match"] for record in records
        )
        return_code = 0
    except NoLogitsAccess as exc:
        payload["status"] = "NO_LOGITS_ACCESS"
        payload["verdict"] = "NO_LOGITS_ACCESS"
        payload["verdict_reason"] = "scores_unreachable"
        payload["error"] = str(exc)
        print(
            "NO_LOGITS_ACCESS " + json.dumps({"face": face, "error": str(exc)}),
            flush=True,
        )
        return_code = 0
    except Exception as exc:  # noqa: BLE001 - retain the probe failure in the bank
        payload["status"] = "ERROR"
        payload["verdict"] = "NEAR_TIE_REFUTED"
        payload["verdict_reason"] = "probe_error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        print(f"GATE11_ERROR face={face} {payload['error']}", flush=True)
        return_code = 1
    (out / f"{face}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"GATE11_FACE_DONE face={face} status={payload['status']} verdict={payload['verdict']} rc={return_code}",
        flush=True,
    )
    return return_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - pre-flight failures need a result file
        face = sys.argv[1] if len(sys.argv) > 1 else "unknown"
        out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "face": face,
            "status": "ERROR",
            "verdict": "NEAR_TIE_REFUTED",
            "verdict_reason": "preflight_or_probe_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        (out / f"{face}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        print(f"GATE11_ERROR face={face} {payload['error']}", flush=True)
        sys.exit(1)
