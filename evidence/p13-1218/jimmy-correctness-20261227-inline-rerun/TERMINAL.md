# Inline correctness rerun terminal (2026-12-27)

- branch: fix/jimmy-correctness-20261226
- head: 79920a1b948a5a1d32e510e5ba7d5ebed15dac81
- run: inline driver on the shared GPU box, 2026-12-27T04:55:12Z -> 2026-12-27T05:06:32Z, one holder, lock free pre and post
- wheel libmlx.so sha256: f16dfeb4eec3503cc14065fdce52fbe26bd32ab1dd2235ee95e5b7d9faaf603c (matches the banked wheel)
- result: FAIL_C13 / EXACTNESS_BLOCKED; no score pass is claimed
- faces complete: 6 of 7 (gemma-4-e4b, llama31-8b, mistral-7b, nemotron-e4b, phi4-mini, qwen35-4b); all bit-identical repeats, graded == fast
- byte-identical to the banked 2026-12-26 run: yes for all 6 completed faces (prompt SHA, stream digests, pin status, digest-changed flag)
- GATE DEVIATION: llama32-3b failed the prompt-identity gate (1022 tokens, sha b1dff6dfe32c1e92df50917e290c3dc9f0bf008f30d3a14b55c3c2602f3ab9e9 vs banked 913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18). Root cause proven: the Llama-3.2 chat template renders the current date; pinning date_string to 26 Dec 2026 reproduces 913107d2 exactly, 27 Dec 2026 gives b1dff6df. Prompt text, model files, tokenizer, wheel unchanged. Harness defect, not engine. Ruling held pending operator approval (pin the template date, or re-stage the answer key).
- gate label source: the FAIL_C13 / EXACTNESS_BLOCKED label is the hardcoded c13 field in the bank/finalize scripts, emitted at bank time; the measured inputs are the per-face pin booleans and bit-identity flags in the face JSONs.
- scope: no gate change, frozen-anchor change, answer-key re-stage, board row, merge, deploy, or vLLM change
