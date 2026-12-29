# RULING-4750 — run 4834 audit terminal

VERDICT: VOID WITH RERUN. Run 4834 ended empty-final with exit 1, no gates or final summary, and an untracked .tmp/clean-stop. It supplies no audit verdict. RULING-4749 remains banked; pull request #23 remains HELD. The lint repair is ordered separately by operator msgId 1587343279928643695.

## Evidence read this turn

- Direct executor state at 2026-12-29T05:36Z shows run 4834 delivered at head 3c2ee868bcb12308672066658f667c8b40c01d1c. Its handoff trigger is empty-final, live output and verdict are null, actual diff is empty, status has one line for .tmp/clean-stop, and the tip has 18476 tracked files. Hosted GitHub and the bare mirror both resolve the record branch to that head.
- CI and checks: the open pull-request count is one, #23 at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. GitHub returns nine check runs, five successful and four skipped, combined status pending with zero statuses, zero reviews, and no link-check entry. The record head returns no check runs and combined status pending with zero statuses.
- Numbers: independent recomputation from the tip manifest gives ten rows, zero at or above 80% decode, minimum 10.067700371260% and maximum 79.244311926606%. Run 4834 produced no performance measurement.

## Ruling

- The empty-final trigger, missing final summary and gates, null live verdict, and untracked stop file are execution defects. Run 4834 is VOID WITH RERUN; a silent retry is not allowed.
- Re-fire the cope-check after the ordered lint repair lands and the record head moves. The new audit must cite that new head.

## Checks

- Identifier scan at the tip, counting git grep content lines plus git ls-files path lines: hostname=0, tailnet=3, operator=15, guest=2, personal-domain=6, personal-email=0; new-file diff count=0. These are pre-existing tree hits and branch items.
- Repository line-wrap detector: new files rc=0; deliberate bad case rc=1. Git diff check rc=0. Fresh archive verification and worktree cleanliness are required after the commit and both remote readbacks.
