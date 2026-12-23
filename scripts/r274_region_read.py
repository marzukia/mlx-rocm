#!/usr/bin/env python3
"""Read and bank the R274 timed-region comparison without using the card."""

import hashlib
import json
import sys
from pathlib import Path

WHEEL_MD5 = "2c9dfd4e5611b5defd39e3d745d4c95d"
PROMPT_SHA256 = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
EXPECTED_GEN8 = "adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def excerpt(path, start, end):
    lines = path.read_text().splitlines()
    return [
        {"line": number, "text": lines[number - 1]} for number in range(start, end + 1)
    ]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: r274_region_read.py REPO GENERATE_PY OUT")
    repo = Path(sys.argv[1]).resolve()
    generate = Path(sys.argv[2]).resolve()
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    r115 = repo / "evidence/p13-1218/r251-pair-repeats/scripts/r115_probe.py"
    harness = repo / "harness/run.py"
    r269 = Path(sys.argv[2]).parent / "r269_probe.py"
    cache = Path(sys.argv[2]).parent / "cache.py"
    a_lines = excerpt(r115, 265, 311)
    b_harness = excerpt(harness, 252, 257)
    b_generate = (
        excerpt(generate, 314, 330)
        + excerpt(generate, 376, 430)
        + excerpt(generate, 432, 493)
    )
    payload = {
        "status": "RULER_QUESTION_OPEN_PENDING_R275",
        "card_seconds": 0,
        "percentage": "NOT_COMPUTED",
        "program_A": {
            "name": "original R115 timed-identity path",
            "source": "evidence/p13-1218/r251-pair-repeats/scripts/r115_probe.py",
            "lines": a_lines,
            "inside": [
                "Prompt loop at lines 284-295; actual batch is 977 tokens for this 978-token prompt, with configured cap 2048.",
                "Cache quantization call and cache-state eval at lines 291-292; kv_bits=None makes quantization a no-op.",
                "Conditional and unconditional memory-release calls at lines 288-289 and 295.",
                "Final model call, logsumexp, greedy sampler, async eval, and first-token wait at lines 298-310.",
            ],
            "outside": [
                "Model loading, tokenizer/encode, counter and holder observations, and the separate eight-token output gate after timed repetitions.",
            ],
        },
        "program_B": {
            "name": "R269 observation probe calling harness identity_run",
            "sources": [
                "scripts/r269_probe.py",
                "harness/run.py",
                "mlx_lm/generate.py",
            ],
            "lines": b_harness + b_generate,
            "inside": [
                "Harness bracket at run.py:252-257 delegates to generate_step with max_tokens=gen_tokens.",
                "generate_step prompt loop at lines 438-474; configured prefill_step_size=2048, actual batch 977 for this prompt.",
                "Sampler selection at line 394 and sampler call at line 429; first-token wait at line 485.",
                "Pre-yield next-token computation and async eval at lines 481-483 because max_tokens=1 does not skip the n=0 next-step branch.",
                "Post-yield memory-release call at line 491 when the list comprehension exhausts the generator at n=0.",
            ],
            "outside": [
                "Model loading, tokenizer/encode, counter and holder observations outside the timer, and the separate eight-token output gate after timed repetitions.",
            ],
        },
        "loaded": {
            "wheel_so_md5": WHEEL_MD5,
            "prompt_sha256": PROMPT_SHA256,
            "prompt_tokens": 978,
            "eight_token_digest": EXPECTED_GEN8,
            "r115_probe_md5": md5(r115),
            "harness_run_md5": md5(harness),
            "r269_probe_md5": md5(r269),
            "generate_py_md5": md5(generate),
            "cache_py_md5": md5(cache),
        },
        "region_difference": {
            "verdict": "DIFFERENT",
            "A_returns_before": "R115 returns [token], phases immediately after the first-token wait at line 311.",
            "B_includes": "The generator's pre-yield next-token _step/async eval at lines 481-483 and post-yield mx.clear_cache() at line 491 are inside the exhausted list-comprehension timed region.",
            "shared": "Both programs use the same shipping wheel, prompt digest, 977-token actual prompt batch, greedy sampler, first-token wait, and prompt-loop cache-release calls.",
        },
        "discriminating_prediction": {
            "intervention": "Match B to A by removing the pre-yield next-token _step/async eval and the post-yield cache release from the timed path, leaving the prompt loop, sampler, and first-token wait unchanged.",
            "prediction": "B's wall moves by approximately 17.5 ms toward A. If the drivers remain separated beyond the pooled three-sigma band in R275, the ruler is the cause and the answer-key re-pointing belongs to the operator.",
        },
    }
    (out / "regions.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    analysis = {
        "status": payload["status"],
        "card_seconds": 0,
        "percentage": "NOT_COMPUTED",
        "region_difference": payload["region_difference"],
        "discriminating_prediction": payload["discriminating_prediction"],
        "loaded": payload["loaded"],
    }
    (out / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R274 timed-region read — zero card",
        "",
        "STATUS=RULER_QUESTION_OPEN_PENDING_R275; CARD_SECONDS=0; PERCENTAGE=NOT_COMPUTED.",
        f"LOADED wheel_so_md5={WHEEL_MD5}; prompt_sha256={PROMPT_SHA256}; prompt_tokens=978; eight_token_digest={EXPECTED_GEN8}.",
        "PROGRAM A bracket: r115_probe.py:278 `with mx.stream(generate.generation_stream):`; lines 284-295 prompt loop with actual batch 977 and configured cap 2048; lines 298-310 sampler/async eval/first-token wait; line 311 `return [token], phases`.",
        "PROGRAM A outside: model loading, tokenizer/encode, counter and holder observations, and the separate eight-token output gate after timed repetitions.",
        "PROGRAM B bracket: harness/run.py:252-257 `return [int(tok) for tok, _ in generate_step(out, model, max_tokens=gen_tokens)]`.",
        "PROGRAM B generate_step: lines 438-474 prompt loop with configured prefill_step_size=2048 and actual batch 977; line 394 sampler selection; line 429 sampler call; line 485 first-token wait.",
        "PROGRAM B additional inside region: lines 481-483 pre-yield next-token _step and async eval; line 491 post-yield `mx.clear_cache()` when the list comprehension exhausts the generator at n=0.",
        "PROGRAM B outside: model loading, tokenizer/encode, counter and holder observations outside the timer, and the separate eight-token output gate after timed repetitions.",
        "REGION_DIFFERENCE=DIFFERENT; A returns before the generator's pre-yield next-token computation and post-yield cache release; B includes both.",
        "DISCRIMINATING_PREDICTION "
        + payload["discriminating_prediction"]["intervention"]
        + " "
        + payload["discriminating_prediction"]["prediction"],
        "NEXT=R275 both drivers in one session, order alternated, two processes each, same state and build, digests printed per process.",
    ]
    (out / "terminal.md").write_text("\n".join(lines) + "\n")
    files = sorted(
        path
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.md", "MD5SUMS", "FILE-COUNT.txt"}
    )
    (out / "MD5SUMS").write_text(
        "".join(f"{md5(path)}  {path.relative_to(out)}\n" for path in files)
    )
    (out / "FILE-COUNT.txt").write_text(f"{len(files)}\n")
    (out / "MANIFEST.md").write_text(
        "# R274 timed-region bank\n\nRaw source inputs are preserved outside this tree. This bank contains exact excerpts, digests, and the zero-card prediction.\n\n"
        + "\n".join(f"- {path.relative_to(out)}" for path in files)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "card_seconds": 0,
                "region_difference": "DIFFERENT",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
