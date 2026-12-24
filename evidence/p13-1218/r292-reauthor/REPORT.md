# R292 reused-Q-chunk re-author

STATUS=REAUTHORED_NO_BUILD_NO_CARD. Base candidate head `17b7e495`; lane branch `candidate/r292-reauthor`. The original `302af976` patch conflicts structurally because Candidate A already hoists Q fragments into registers and aliases Q with KV.

The applied change touches `mlx/backend/rocm/flash_attention_wmma.hip` at lines 180 and 604–606. It makes the existing single Q-chunk alias explicit in the host allocation. Relative to the candidate kernel, the re-authored hunk changes no arithmetic, launch geometry, or measured Candidate A behavior.

Before digest: `f2fbff7aca5fc0cb2755468f765e32b0`. After digest: `4e8e0659034f980c624f28c3bcf48a0e`. A clean-worktree `git apply --check` returned 0; `git diff --check` also returned 0. Exact output is in `attempt1/apply-check.log`.

PREDICTION: a later build of this re-author will keep phi4-mini wall within the candidate/control paired spread, because Candidate A already performs the single-chunk reuse; a new 6.32 ms-class gain would falsify that prediction. The earlier 6.32 ms figure came from a different wheel and is not a forecast here.

No build, card measurement, merge, or pull-request head change was made for R292. The R294 build running separately is not an R292 build.
