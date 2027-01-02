# RULING-4976 — unclean audit terminal and required rerun

VERDICT: VOID-WITH-RERUN. Run 4974 produced no accepted audit terminal.

Run 4974 ended unclean at `2027-01-02T01:55:56Z` with kill reason `mem-soft`, memory peak `8589934592` bytes against an `8G` cap. Gate results are absent, `pushed=false`, and no verdict card was produced. Salvage ref `fleetwork-salvage/4974` at `0b84cef13d2d4eac7d3b3762199e3d2847e29fe8` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

Piboy fleet message `17464` and hall-monitor issue `#1358` comment `8296245614` require an operator deviation before continuation. The durable operator orders read this turn contain the standing order “Stop blocking it on me, there is nothing to discuss” and “Deviations are not accepted, it must be byte exact,” but no operator-authored deviation for this run.

## Required next action

Preserve the original run row, salvage, and worktree. Obtain the operator deviation before a fresh bounded read-only audit of RULING-4975. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, or vLLM change is authorized.
