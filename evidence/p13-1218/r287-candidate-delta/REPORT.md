# R287 candidate delta proof

STATUS=COMPLETE_WITH_FINDINGS. This was zero-card file work; no build, measurement run, merge, or pull-request head change was made.

## Object proof

PRODUCT_DELTA=PASS. The candidate head descends from the pull-request head. Within product source paths, the only changed file is `mlx/backend/rocm/flash_attention_wmma.hip`, with 42 insertions and 27 deletions. The `qmm.hip` blob is identical at both heads.

WHOLE_TREE_DELTA=9 changed paths. Eight additional paths are evidence or probe files, so the whole-tree claim that the candidate is the pull-request head plus only the attention change is false. `object-report.json` lists every path, status, blob ID, and numstat row.

## Candidate binary and answer key

CANDIDATE_WHEEL_PROVENANCE=PASS. Six lines in the R255 terminal tie wheel `2c9dfd4e5611b5defd39e3d745d4c95d` to candidate head `17b7e4953e37187595d783d51704f4fb879998e1`. All 21 R279 board processes also carry that wheel MD5.

ANSWER_KEY=FAIL. The active pins at the candidate revision were compared with the first eight generated tokens in all 21 raw R279 board processes. Six faces match in all three processes each. `qwen35-4b` matches in zero of three processes: candidate `692de18e769cf3184c407587afd1dc60b7fbf6038d25d58418edb78f1966d373` versus pin `eed7f4d0a40320b6510af287af01b906c4c7133ce9e672c8c969f794f66ea5df`.

All seven faces match the active pin prompt token counts, prompt text SHA, prompt form, and wheel. R279 does not record the full 512-token pin stream, so the comparison is limited to the first eight tokens.

## Provenance finding

R279_RAW_REPO_HEAD_DIFFERS_FROM_CANDIDATE_HEAD. The raw R279 processes record live repo head `39610a542d181971ae30643ca64691f7c7777d31`, not `17b7e495`. The candidate binary link therefore rests on the wheel MD5 and the separate R255 provenance, not on the raw repo-head field.

## Reproduction

Run `python3 scripts/r287_proof.py <repo> <out-dir>` to regenerate the object report, answer-key report, provenance record, and product diff. `product-diff.json` is the applied Git diff, not a patch artifact.

Identifier scan: 0 hits. Wrap check: 0 hits.
