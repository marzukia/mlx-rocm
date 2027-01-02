# RULING-4979 — unclean 262K focused gap-analysis terminals

VERDICT: VOID-WITH-RERUN for runs 4978 and 4979. Neither produced an accepted gap-analysis card.

## Run 4978 — attention and projection paths

Ended unclean at `2027-01-02T03:09:21Z` with kill reason `budget-tokens`. Input plus output plus cache-read was `281468` tokens against a `262000` token budget, an overage of `19468`; reasoning was `6269` and is reported separately. Gate results are absent, `pushed=false`, and no branch was delivered. Salvage ref `fleetwork-salvage/4978` at `5cd50cce019b430e121497cea650a497f2cbb442` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

## Run 4979 — matrix and quantized paths

Ended unclean at `2027-01-02T03:09:24Z` with kill reason `budget-tokens`. Input plus output plus cache-read was `469541` tokens against a `262000` token budget, an overage of `207541`; reasoning was `7444` and is reported separately. Gate results are absent, `pushed=true` but `push_verified=null`, and the branch remains at base `2f6a74fe47d9b85f2bfdb3f1e4e2daed96b48fc2`; the hosted branch ref returned 404. Salvage ref `fleetwork-salvage/4979` at `3f2942585e9a52c9eb98e1ff871f6b468b773dcf` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

Piboy fleet messages `17470` and `17471` and hall-monitor issue `#1380` comments `8297517527` and `8297522913` require an operator deviation before continuation.

## Required next action

Preserve both original run rows, both salvage refs, and both worktrees. Obtain the operator deviation before another launch. The reference checkout was verified this turn on the measurement box at head `9ad28c31f576d14d681ab4880dea4d61ad112af1`, with origin `github.com/ggml-org/llama.cpp`; the concrete checkout path is retained in the private run records and is not reproduced in this public ruling. This is a source-location check, not a new measurement.

A fresh review must use the explicit reference checkout, a narrower source set, and an explicitly approved token budget. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, or vLLM change is authorized.

## Run 4982 salvage continuation record

- Branch: `review/r4982-structural-path-map`, created from record `4a1043ff15fb2b4f7fbd5b12633de1fa06aab9a4`; salvage `fleetwork-salvage/4979` remains preserved.
- Card: [R4982 structural path map](https://github.com/marzukia/mlx-rocm/blob/review/r4982-structural-path-map/evidence/p13-1218/r4960-focused-gap-reviews/R4982-STRUCTURAL-PATH-MAP-CARD.md) (branch `review/r4982-structural-path-map`; the delivered commit is recorded in the run summary).
- Result: source-level structural hypotheses only; no new decode measurement. Gates are NOT RUN because no Python file changed.
