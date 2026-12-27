# RULING-4560 — review terminal with stale CI

VERDICT: VOID WITH RERUN.

## Four-fetch at 2026-12-26T15:42Z

- Actual diff and tip: PR #1248 at `c93f2c96123e74d131904fd8fc496e7151c85da2` against `e8890d8eafa16e15b4e6d60d3fe992c9fab3a990` contains three files, 11 additions, and 5 deletions, recomputed from the file API rows. The actual patch and changed tip files were read. The later squash merge is `30372443678eefc59c870ec62e97d45042168d02` at 15:29:47Z; it is a separate act, not evidence that the review terminal was clean.
- CI and links: review comment 8096562753 was posted at 15:27:52Z and says lint-and-check was in progress and doc-drift was skipped. Workflow `51966507196` had already completed successfully at 15:26:36Z. The current head has three successful observed checks (`lint-and-check`, `main-root-guard`, `size`) and two skips (`doc-drift`, `auto-tag`); commit status is pending with zero status objects. The reviewed workflow has no separate link-check job; all five observed check runs are accounted for.
- Worktree: the run 4560 worktree status read is clean; no scratch finding is made.
- Numbers: the three-file and 11-addition/5-deletion counts were recomputed from absolutes. No performance anchor or banked performance row applies to this control-plane review.

## Ruling

C4 and the stale-number control make the terminal void with rerun. The reviewer reported PASS after using a CI observation that was already stale when the comment was posted. The later green workflow and merge do not retroactively make that terminal admissible.

## Next action

A fresh independent audit of the terminal and its evidence is required. No new merge, deploy, gate change, frozen-anchor change, answer-key change, board change, or vLLM change is ordered by this ruling.
