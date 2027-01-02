# RULING-4977 — unclean gap-analysis terminal and required rerun

VERDICT: VOID-WITH-RERUN. Run 4975 produced no accepted gap-analysis card.

Run 4975 ended unclean at `2027-01-02T02:48:07Z` with kill reason `budget-tokens`. Input plus output plus cache-read was `253467` tokens against a `120000` token budget, an overage of `133467`; reasoning was `4393` and is reported separately. Gate results are absent, `pushed=true` but `push_verified=null`, and the hosted branch ref returned 404 while the bare branch resolved `0cb23ddd44c231886d21da2fec5135ac48df9225`. Salvage ref `fleetwork-salvage/4975` at `2ca0fe2054763727dfb4c065e9143ba76f3ba318` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

Piboy fleet message `17467` and hall-monitor issue `#1380` comment `8297161691` require an operator deviation before continuation.

Reference source was verified this turn on the measurement box at head `9ad28c31f576d14d681ab4880dea4d61ad112af1`, with origin `github.com/ggml-org/llama.cpp`. The required matrix and attention files are present. The concrete checkout path is retained in the private run record and is not reproduced in this public ruling. This is a source-location check, not a new measurement.

## Required next action

Preserve the original run row, salvage, and worktree. Obtain the operator deviation before a fresh bounded read-only gap analysis using that explicit reference checkout and a narrower token and source budget. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, or vLLM change is authorized.
