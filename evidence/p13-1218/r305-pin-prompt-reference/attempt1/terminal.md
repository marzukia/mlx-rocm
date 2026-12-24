# R305 pin-prompt reference — attempt 1

RULING-4447 zero-card digest check

START=2026-12-24T11:24:06Z

Command: `sha256sum harness/battery/identity_prompt.txt`
Output: `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc  harness/battery/identity_prompt.txt`

Command: Python comparison of the prompt-file SHA-256 with `evidence/p13-1218/r296-reference-run/attempt2/comparison-inputs/stored_answer.json` field `prompt_sha`.
Output:
```
prompt_file_sha256=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
stored_prompt_sha=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
digest_match=True
stored_answer_file_sha256=f6e9dc396bbce3bf01bb1808183c06350630dac4f2ded85b2538afad2258b8d2
stored_tokens_field_count=512
stored_prompt_tokens_metadata=1005
```

RULING-4447 result: PASS. The repo identity prompt file and the stored prompt SHA are identical. The stored-answer file itself has SHA-256 `f6e9dc396bbce3bf01bb1808183c06350630dac4f2ded85b2538afad2258b8d2`; its `tokens` field is the 512-token generated answer, not the 1005 prompt ids. The 1005 raw ids were preserved from the R296 dry prompt as `prompt-ids.json`; their graded prompt digest is `c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6`.

DONE=2026-12-24T11:24:06Z
GPU measurement

Lock preflight (before launch): `/var/tmp/gpu.lock.1 state=HELD`; the holder was R309 `bash /var/tmp/r309_remote_build.sh`. `/tmp/r40r-test-home/gpu.lock.1 state=MISSING`. The job staggered. At `2026-12-24T11:25:00Z`, `/var/tmp/gpu.lock.1 state=FREE` and the test lock remained `MISSING`.

Command: from hydrogen, `ssh andryo@100.78.68.72` with `REPO=/var/tmp/r269-live-39610a54`, `OUT=/var/tmp/r305-attempt1-20261224`, `HARD_STOP=150`, `PORT=59997`, `LOCK_PATH=/var/tmp/gpu.lock.1`, the required server/GGUF paths, and `R305_PROMPT_IDS=/var/tmp/r305-prompt-ids.json`; the remote invocation was `timeout --signal=TERM --kill-after=10 150 /var/tmp/r305-scripts-fd4e5540/r296_run.sh`.
Output:
```
LAUNCH_START=2026-12-24T11:25:38Z
R296-FILE path=<HOME>/models/Qwen3.5-4B-Q4_K_M.gguf md5=90e294d83e1846226b2507426510b689
R296-FILE path=<HOME>/llama.cpp/build-rocm/bin/llama-server md5=3c1f5c632b780f3ec521526ed8a96f6b
R296-CLIENT-DONE {"build_id": "9ad28c31f576d14d681ab4880dea4d61ad112af1", "first8": [90700, 8340, 25, 271, 16, 13, 220, 2972], "generated_count": 32, "generated_text": "Thinking Process:\\n\\n1.  **Analyze the Request:**\\n    *   Input: A short story/essay about a harbor at work (dawn", "model_file_md5": "90e294d83e1846226b2507426510b689", "prompt_sha256": "c0bbac325506688509b86c553196904cb3710fd24dab9a9e64e575fe4160cde6", "prompt_tokens": 1005, "server_md5": "3c1f5c632b780f3ec521526ed8a96f6b", "status": "COMPLETE"}
R296-DONE iso=2026-12-24T11:25:51Z active_card_elapsed_s=13 run_rc=0
LAUNCH_DONE=2026-12-24T11:25:51Z rc=0
```

Processed prompt tokens: `1005`; server `prompt_n`: `1005`; generated tokens: `32`; first 8 generated ids: `[90700, 8340, 25, 271, 16, 13, 220, 2972]`. Decoded prefix: `Thinking Process:\n\n1.  **Analyze the Request:**\n    *   Input: A short story/essay about a harbor at work (dawn`.

RULING-4444 section 4 read: `NOT_STORED_ANSWER`. The stored first eight are `[8160, 579, 264, 7047, 1817, 421, 11177, 310]`; the observed first eight are the current vehicle's `90700, 8340, 25, 271, 16, 13, 220, 2972` form. Settings attribution: the stored answer was staged under settings the current vehicle does not use. No speed claim or percentage is made. Post-job `/var/tmp/gpu.lock.1 state=FREE`.

GATES

Command: `git ls-files '*.py' | grep -v '^evidence/' | xargs ruff check`
Exact output tail: `Found 1133 errors.` / `[*] 368 fixable with \`--fix\` (206 unsafe fixes available with \`--fix --unsafe-fixes\`).`; `rc=123`.

Command: `git ls-files '*.py' | grep -v '^evidence/' | xargs ruff format --check`
Exact output: `61 files would be reformatted, 175 files already formatted`; `rc=123`.

Command: `cd python/tests && PYTHONPATH=. /srv/fleetwork/tmp-qmlx/venv/bin/python -m unittest test_fast_sdpa test_fast_gated_delta test_quantized`
Exact output tail: `Ran 79 tests in 0.008s` / `FAILED (errors=59, skipped=20)`; `rc=1`.

Artifact validation output tail: `artifact_validation=PASS prompt_tokens=1005 generated=32 first8=[90700, 8340, 25, 271, 16, 13, 220, 2972]`.
Identifier check output: `identifier_hit_count=1`.

DONE=2026-12-24T11:32:44Z
GPU=COMPLETE
