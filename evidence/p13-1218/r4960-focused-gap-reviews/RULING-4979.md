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

## Card link — structural path-map review (run 4981)

Card: https://github.com/marzukia/mlx-rocm/blob/ba92a27e0915ba689037d7884858c23892e61256/evidence/p13-1218/r4960-focused-gap-reviews/STRUCTURAL-PATH-MAP-4981-CARD.md

Branch: `card/4981-structural-path-map-432cc904`; base: `432cc9044bdefa070d8c3e0bfe7e51997b6e6b12`. Candidate `c3b59f3e41380f4197f0df079bae2b6d766290e2`; rollback `def837d62b47c7724a214c6cce86abdec73148cd`. Runs 4978/4979 remain VOID-WITH-RERUN; this is the operator-approved no-token-limit review, not a silent retry. Reference head `9ad28c31f576d14d681ab4880dea4d61ad112af1` was verified on the measurement box. No new benchmark or gates were run.
