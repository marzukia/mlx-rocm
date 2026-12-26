# RULING-4555 — review terminal with epilogue and probe findings

VERDICT: VOID WITH RERUN; REVIEW-FAIL FINDINGS STAND.

## Four-fetch at 2026-12-26T15:01:59Z

- Run record: run 4555 completed at 14:59:14Z and points to PR comment 8095958686, whose final line is `REVIEW-FAIL`; the record says `dirty_at_end=false` and carries `epilogue_gap=["memory"]`.
- Actual exit state: the review worktree contained `.tmp/clean-stop` (one untracked path, 25 bytes, stamped 14:59:05Z) before cleanup. Only that known scratch file was removed; the subsequent porcelain read was empty. The terminal defect remains a C4 rerun trigger.
- Actual diff and tip: PR #1238 at `2f22a1d250c0982471581b2f872906ee217ccb3b` against `770a5679b3f6a29b87708365deb5e1167f116921` contains 16 files, 687 additions, and 24 deletions, recomputed from the file API rows. The tip source shows the already-terminal early return in `fleet/terminal_fidelity.py` and blanket heredoc-body removal in `deploy/fleetwork/epilogue_guard.py`.
- CI and links: workflow `51962582750` is `completed/success`; the five observed check runs are three successes (`lint-and-check`, `main-root-guard`, `size`) and two skips (`doc-drift`, `auto-tag`). Commit status is `pending` with zero status objects. The reviewed workflow has no separate link-check job; all five observed check runs are accounted for.
- Current target: PR #1238 remains open and is `BEHIND` after main advanced to `e8890d8eafa16e15b4e6d60d3fe992c9fab3a990`; the reviewed base is no longer current.
- Numbers and probes: the probe log shows two failed tests, with first/replay statuses 200/409 for both the falsey push-gap and empty-epilogue-gap cases. The heredoc probe records a real stub call to `/api/fleet/say` while the scanner reports `say=0` and `epilogue_gap=["say"]`. These are direct probe outputs; no performance anchor or banked performance row applies to this control-plane review.

## Ruling

C4 makes the terminal void with rerun because it exited with an untracked path despite its clean record. The two review findings are valid and require the doer's one fix round. C14 requires re-scoping because the pull request base moved after the review terminal and before this ruling. The REVIEW-FAIL card is retained as evidence, not accepted as a clean terminal or as a merge approval.

## Next action

The doer must fix falsey replay handling and heredoc filtering in one fix round, rebase PR #1238 onto the current main, and push the branch. Another fresh agent must re-review the new head; no manual run-record rewrite, merge, deploy, or vLLM change is ordered. No gate change, frozen-anchor change, answer-key change, or board change is made.
