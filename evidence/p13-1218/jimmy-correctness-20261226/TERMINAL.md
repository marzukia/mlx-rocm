# Inline correctness terminal

- branch: fix/jimmy-correctness-20261226
- base: a68409628a769bb6d9ee3f14f82cfd6a63b69f55
- head: recorded in the pull-request body and final terminal
- engine changed files: mlx/backend/rocm/quantized/qmm.hip
- evidence files: evidence/p13-1218/jimmy-correctness-20261226/ (26 files)
- harness diff: false
- wheel MD5: 65e590de5f10ace9308b0d7ebf156553
- wheel SHA-256: 691bf3cc8e2feb7710f8e8e6e82359e29d31e6be0c703bf89e9b4a0c66e523c3
- wheel libmlx.so SHA-256: f16dfeb4eec3503cc14065fdce52fbe26bd32ab1dd2235ee95e5b7d9faaf603c
- result: FAIL_C13 / EXACTNESS_BLOCKED; no score pass is claimed
- deterministic runs: seven faces complete; two repeats per face; all graded/fast token streams and captured logits match internally; all repeats are bit-identical
- reference comparison: frozen logits pins do not match on any face; mistral-7b, phi4-mini, and llama31-8b retain their token-stream pins; the other four faces do not retain their token-stream pins
- before/after digests: each face record in SUMMARY.json and raw/ contains the original fast, graded, and observed digests
- lint: changed-file pre-commit checks pass after Black formatted raw/probe.py; CI job 160792826374 initially failed on that file; targeted and changed-file rechecks pass; clang-format-diff and git diff --check pass; whole-file HIP format scan retains pre-existing violations
- identifier hit count: 0
- line-wrap hit count: 0
- worktree cleanliness: clean at the pushed head; no untracked files
- scope: no gate change, frozen-anchor change, answer-key re-stage, board row, merge, deploy, or vLLM change
