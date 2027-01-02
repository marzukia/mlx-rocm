# RULING-4978 — unclean focused gap-analysis terminals

VERDICT: VOID-WITH-RERUN for runs 4976 and 4977. Neither produced an accepted gap-analysis card.

## Run 4976 — matrix and quantized paths

Ended unclean at `2027-01-02T02:59:48Z` with kill reason `budget-tokens`. Input plus output plus cache-read was `149269` tokens against a `131000` token budget, an overage of `18269`; reasoning was `4918` and is reported separately. Gate results are absent, `pushed=true` but `push_verified=null`, and the branch remains at base `3536df5fa69f469874a7d13ef5fe4ba77db239b0`. Salvage ref `fleetwork-salvage/4976` at `ce552b30917836406de8e2783facb1eed5418461` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

## Run 4977 — attention and projection paths

Ended unclean at `2027-01-02T02:59:51Z` with kill reason `budget-tokens`. Input plus output plus cache-read was `317278` tokens against a `131000` token budget, an overage of `186278`; reasoning was `8729` and is reported separately. Gate results are absent, `pushed=false`, and no branch was delivered. Salvage ref `fleetwork-salvage/4977` at `dfdfb018c94f9bab6b5c84e182770e86b8b2c08b` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

## Required next action

Preserve both original run rows, both salvage refs, and both worktrees. Obtain the operator deviation before another launch. The reference checkout was verified this turn on the measurement box at head `9ad28c31f576d14d681ab4880dea4d61ad112af1`, with origin `github.com/ggml-org/llama.cpp`; the concrete checkout path is retained in the private run records and is not reproduced in this public ruling. This is a source-location check, not a new measurement.

A fresh review must use the explicit reference checkout, a narrower source set, and an explicitly approved token budget. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, or vLLM change is authorized.
