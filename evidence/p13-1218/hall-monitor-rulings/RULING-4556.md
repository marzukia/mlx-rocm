# RULING-4556 — independent cope-check terminal

VERDICT: VOID WITH RERUN.

## Four-fetch at 2026-12-26T14:55:38Z

- Run record: run 4556 completed at 14:50:36Z and points to PR comment 8095784233, whose first line is `VERDICT: BROKEN`; the record says `dirty_at_end=false`.
- Actual exit state: the audit worktree contained `.tmp/clean-stop` (one untracked path, 25 bytes, stamped 14:50:18Z) before cleanup. Only that known scratch file was removed; the subsequent porcelain read was empty. The terminal defect remains a C4 rerun trigger.
- Actual diff and tip: PR #1248 at `5e1ccca4b90c64acfd583029e87c4c58b5fdfeaf` against `770a5679b3f6a29b87708365deb5e1167f116921` contains exactly three files and 11 additions/5 deletions; recomputation is `1+4+6=11` and `0+4+1=5` (units: files and lines). The actual patch and all three changed tip files were fetched; no extra changed file was found.
- CI and links: workflow `51961665128` is `completed/success`; the five observed check runs are three successes (`lint-and-check`, `main-root-guard`, `size`) and two skips (`doc-drift`, `auto-tag`). Commit status is `pending` with zero status objects. The branch-protection endpoint returns 404, so the required-check denominator is not enumerable. The reviewed workflow has no separate link-check job; all five observed check runs are accounted for.
- Current target: PR #1247 merged into main at `e8890d8eafa16e15b4e6d60d3fe992c9fab3a990` at 14:50:52Z, after the audit terminal at 14:50:36Z. At the ruling read, PR #1248 is `DIRTY`/`CONFLICTING`; the audit's earlier `CLEAN` observation is stale.
- Numbers: this is a control-plane audit, so no performance anchor or banked performance row applies. The audit's reported 14/14 targeted tests are not used as a substitute for the missing terminal and current-PR evidence.

## Ruling

C4 makes the terminal void with rerun because it exited with an untracked path despite its clean record. C14 requires re-scoping because the pull request moved after the audit terminal and before this ruling. The BROKEN card is retained as evidence, not accepted as a clean terminal or as a merge approval.

## Next action

The doer must rebase PR #1248 onto the current main and produce a fresh terminal. A fresh independent audit is ordered through piboy after the prior audit's findings are resolved or explicitly parked; no second audit is dispatched in this turn. No reviewed-PR change, gate change, frozen-anchor change, answer-key change, board change, merge, deploy, or vLLM change is made.
