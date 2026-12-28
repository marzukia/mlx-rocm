#!/usr/bin/env python3
"""Inline deterministic paired-path probe for the correctness lane."""

import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(os.environ.get("INLINE_REPO", "<VAR_TMP>/inline-build-src"))
sys.path.insert(0, str(REPO / "harness"))
import run as R
from mlx_lm.generate import generate_step, make_prompt_cache

FACES = {
    "gemma-4-e4b": {
        "model": "<HOME>/models/gemma-4-e4b-it-4bit",
        "window": 512,
        "divergence": 110,
        "prompt_tokens": 982,
        "prompt_sha": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
        "graded_stream": "aeb5a5de4dd6b762",
        "graded_logits": "5a107b789bb1e6e8b670d0a0fcc6b126dac5414e9bcc86b1b6532db3ee5f6e73",
        "original_fast_stream": "5f937d2cbbf616a7",
        "original_fast_logits": "0b3fb140d5bd14856cf25535a8628a582214a3d64f522be8537fc6a545bc030e",
    },
    "nemotron-e4b": {
        "model": "<HOME>/models/Nemotron-3.5-Bolt-E4B-4bit",
        "window": 512,
        "divergence": 11,
        "prompt_tokens": 982,
        "prompt_sha": "313a3374c999c3fb203ce7e6d6a58f60c876ab0413263a938a7ec18e6d97f6d3",
        "graded_stream": "fe50ed9fd0a14430",
        "graded_logits": "2f8936fee9b730627eec465b79e415be17d459476b380ff365402e4e292f7660",
        "original_fast_stream": "102b6fdd558e5c1a",
        "original_fast_logits": "46684db5a98c0ee8682a6d13dfe62c95bb149be063afd14942607a470b1666ab",
    },
    "qwen35-4b": {
        "model": "<HOME>/models/Qwen3.5-4B-4bit",
        "window": 512,
        "divergence": 20,
        "prompt_tokens": 1005,
        "prompt_sha": "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6",
        "graded_stream": "05add9c36cec79f8",
        "graded_logits": "afc7059c55aee53c1eddc150b5171b866151c248e56740ce7c4ecfc6bb3e9582",
        "original_fast_stream": "888184f8ef357ff5",
        "original_fast_logits": "055631c0e997a325400b12a062f39fc80938c185d570bd7a6341d10d46bb3e2d",
    },
    "llama32-3b": {
        "model": "<HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
        "window": 475,
        "divergence": 384,
        "prompt_tokens": 1022,
        "prompt_sha": "913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18",
        "graded_stream": "ab186950fecfc830",
        "graded_logits": "520d9c34bf3ca33ddf85757eaf4dfe49b9d64e1ae68cc776111aa2e466eef2c7",
        "original_fast_stream": "e89829773fe70ce8",
        "original_fast_logits": "c6a1687c240b3209fea36d743e8d0235103fb8594e3224b3669cc1e8a9e4a428",
    },
    "phi4-mini": {
        "model": "<HOME>/models/Phi-4-mini-instruct-q8full",
        "window": 512,
        "divergence": 511,
        "prompt_tokens": 978,
        "prompt_sha": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da",
        "graded_stream": "58e53916347f3df2",
        "graded_logits": "882c8af80a3a12b9f88bbf3c733961b92524b91baa2f63f0e49ee0d3f5517274",
        "original_fast_stream": "58e53916347f3df2",
        "original_fast_logits": "cac5152905424ee85bda1d39af1309bbf0fcc3cb39ff763d8f3b9d6dfa2b40b7",
    },
    "mistral-7b": {
        "model": "<HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5",
        "window": 300,
        "divergence": 299,
        "prompt_tokens": 1079,
        "prompt_sha": "69095c639045b164f4e2e1cc7b82f050c28bf1057d9dc847abfadebeba38378e",
        "graded_stream": "49ff49b9811b76cc",
        "graded_logits": "d6465694d673ba5ea99602fa2346eb4f3463600d2d952302428c4929e9ca671b",
        "original_fast_stream": "49ff49b9811b76cc",
        "original_fast_logits": "c2d87c6200aa2403adcb3677e0fceb06d69b1c947138011d0188c8dbc0cecf0a",
    },
    "llama31-8b": {
        "model": "<HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2",
        "window": 463,
        "divergence": 462,
        "prompt_tokens": 1022,
        "prompt_sha": "1e07be4a4520e9bd3ad228376918f32d33443a0f48f0099b16feac67886bc967",
        "graded_stream": "356dd8d92938eef9",
        "graded_logits": "97625d166ce74b239734bb1cd617be5fb97c7571c6048468e3a7ebf8cc28c169",
        "original_fast_stream": "356dd8d92938eef9",
        "original_fast_logits": "ad8ac0896136c938caefbcb8255b6fe165c16990ea88b92de6cf02cd31a1794c",
    },
}


def stream_sha(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def prompt_sha(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


def capture_logits(logits):
    mx.eval(logits)
    values = np.array(logits.astype(mx.float32)).reshape(-1)
    indices = np.argpartition(values, -2)[-2:]
    indices = sorted(indices, key=lambda index: float(values[index]), reverse=True)
    return {
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "shape": list(logits.shape),
        "top2_token_ids": [int(index) for index in indices],
        "top2_scores": [float(values[index]) for index in indices],
    }


def graded_run(model, ids, window, divergence):
    captures = []
    calls = [0]

    def capture(_tokens, logits):
        step = calls[0]
        calls[0] += 1
        if step == divergence:
            captures.append(capture_logits(logits))
        return logits

    prompt = mx.array(list(ids), dtype=mx.int32)
    tokens = [
        int(token)
        for token, _ in generate_step(
            prompt, model, max_tokens=window, logits_processors=[capture]
        )
    ]
    if len(captures) != 1:
        raise RuntimeError(f"graded capture count={len(captures)}")
    return {
        "token_ids": tokens,
        "stream_sha": stream_sha(tokens),
        "capture": captures[0],
    }


def fast_run(model, ids, window, divergence):
    cache = make_prompt_cache(model, max_kv_size=None)
    if len(ids) > 1:
        logits = model(mx.array([ids[:-1]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(mx.array([ids[-1:]], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    captured = capture_logits(logits) if divergence == 0 else None
    current = int(mx.argmax(logits[0, -1]))
    tokens = [current]
    for step in range(1, window):
        logits = model(mx.array([[current]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        if step == divergence:
            captured = capture_logits(logits)
        current = int(mx.argmax(mx.squeeze(logits)))
        tokens.append(current)
    if captured is None:
        raise RuntimeError("fast capture missing")
    return {"token_ids": tokens, "stream_sha": stream_sha(tokens), "capture": captured}


def add_output_control(result, tokenizer, window):
    tail_ids = result["token_ids"][-64:]
    tail_text = tokenizer.decode(tail_ids)
    problems, notes = R.token_stream_sanity(result["token_ids"], window)
    tail_problems, tail_notes = R.token_stream_sanity(tail_ids, len(tail_ids))
    result.update(
        {
            "tail_text": tail_text,
            "full_stream_problems": problems,
            "full_stream_notes": notes,
            "tail_problems": tail_problems,
            "tail_notes": tail_notes,
            "tail_end_garbage": bool(tail_problems) or "\ufffd" in tail_text,
        }
    )


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in FACES:
        raise SystemExit("usage: probe FACE MODEL_SRC OUT_DIR")
    face, model_src, out_dir = sys.argv[1:]
    config = dict(FACES[face])
    config["model"] = model_src
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, resolved = R.load_engine(model_src)
    text = (REPO / "harness/battery/identity_prompt.txt").read_text()
    ids = R.encode(tok, text, chat=True)
    if len(ids) != config["prompt_tokens"] or prompt_sha(ids) != config["prompt_sha"]:
        raise RuntimeError(
            f"prompt identity mismatch tokens={len(ids)} sha={prompt_sha(ids)}"
        )
    wheel = Path(mx.__file__).resolve().parent / "lib/libmlx.so"
    payload = {
        "face": face,
        "model_src": model_src,
        "resolved_model": str(resolved),
        "repo": str(REPO),
        "wheel_so_md5": hashlib.md5(wheel.read_bytes()).hexdigest(),
        "wheel_so_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "prompt_tokens": len(ids),
        "prompt_sha256": prompt_sha(ids),
        "window": config["window"],
        "divergence": config["divergence"],
        "reference": {
            k: config[k]
            for k in (
                "graded_stream",
                "graded_logits",
                "original_fast_stream",
                "original_fast_logits",
            )
        },
        "records": [],
    }
    print(
        "INLINE_ENV "
        + json.dumps(
            {
                k: payload[k]
                for k in (
                    "face",
                    "wheel_so_md5",
                    "wheel_so_sha256",
                    "prompt_tokens",
                    "prompt_sha256",
                    "window",
                    "divergence",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print(
        "INLINE_KNOBS "
        + json.dumps(
            {
                k: os.environ.get(k)
                for k in sorted(os.environ)
                if k.startswith("MLX_ROCM_")
                or k in ("MLX_GDN_FUSE_MODEL", "MLX_QMV_NO_WIDE")
            },
            sort_keys=True,
        ),
        flush=True,
    )
    for repeat in range(2):
        record = {"repeat": repeat}
        for path, runner in (("graded", graded_run), ("fast", fast_run)):
            mx.clear_cache()
            result = runner(model, ids, config["window"], config["divergence"])
            add_output_control(result, tok, config["window"])
            record[path] = result
            print(
                "INLINE_PATH "
                + json.dumps(
                    {
                        "face": face,
                        "repeat": repeat,
                        "path": path,
                        "stream_sha": result["stream_sha"],
                        "logits_sha256": result["capture"]["sha256"],
                        "shape": result["capture"]["shape"],
                        "top2_token_ids": result["capture"]["top2_token_ids"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        record["stream_match"] = (
            record["graded"]["token_ids"] == record["fast"]["token_ids"]
        )
        record["logits_match"] = (
            record["graded"]["capture"]["sha256"] == record["fast"]["capture"]["sha256"]
        )
        payload["records"].append(record)
        (out / f"{face}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
    first, second = payload["records"]
    payload["bit_identical_repeats"] = all(
        first[path]["token_ids"] == second[path]["token_ids"]
        and first[path]["capture"]["sha256"] == second[path]["capture"]["sha256"]
        for path in ("graded", "fast")
    )
    payload["graded_stream_pin_match"] = all(
        r["graded"]["stream_sha"] == config["graded_stream"] for r in payload["records"]
    )
    payload["graded_logits_pin_match"] = all(
        r["graded"]["capture"]["sha256"] == config["graded_logits"]
        for r in payload["records"]
    )
    payload["fast_stream_pin_match"] = all(
        r["fast"]["stream_sha"] == config["graded_stream"] for r in payload["records"]
    )
    payload["fast_logits_pin_match"] = all(
        r["fast"]["capture"]["sha256"] == config["graded_logits"]
        for r in payload["records"]
    )
    payload["all_paths_match"] = all(
        r["stream_match"] and r["logits_match"] for r in payload["records"]
    )
    payload["digest_changed_vs_original"] = any(
        r["fast"]["capture"]["sha256"] != config["original_fast_logits"]
        for r in payload["records"]
    )
    full_stream_ok = all(
        not record[path]["full_stream_problems"]
        and not record[path]["tail_problems"]
        and not record[path]["tail_end_garbage"]
        for record in payload["records"]
        for path in ("graded", "fast")
    )
    payload["full_output_control"] = {
        "status": (
            "PASS"
            if payload["bit_identical_repeats"]
            and payload["all_paths_match"]
            and full_stream_ok
            else "FAIL"
        ),
        "window": config["window"],
        "tail_window": 64,
        "full_stream_problems": [
            {
                "repeat": record["repeat"],
                "path": path,
                "problems": record[path]["full_stream_problems"],
            }
            for record in payload["records"]
            for path in ("graded", "fast")
            if record[path]["full_stream_problems"]
        ],
        "tail_problems": [
            {
                "repeat": record["repeat"],
                "path": path,
                "problems": record[path]["tail_problems"],
            }
            for record in payload["records"]
            for path in ("graded", "fast")
            if record[path]["tail_problems"]
        ],
        "tail_end_garbage": any(
            record[path]["tail_end_garbage"]
            for record in payload["records"]
            for path in ("graded", "fast")
        ),
    }
    payload["status"] = "COMPLETE"
    (out / f"{face}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        "INLINE_FULL_OUTPUT "
        + json.dumps(payload["full_output_control"], sort_keys=True),
        flush=True,
    )
    print(
        "INLINE_FACE_DONE "
        + json.dumps(
            {
                k: payload[k]
                for k in (
                    "face",
                    "bit_identical_repeats",
                    "graded_stream_pin_match",
                    "graded_logits_pin_match",
                    "fast_stream_pin_match",
                    "fast_logits_pin_match",
                    "all_paths_match",
                    "digest_changed_vs_original",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if payload["full_output_control"]["status"] == "PASS" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"INLINE_ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
