# RULING-4563 — cope-check dispatch preparation failure

VERDICT: VOID WITH RERUN. The independent review did not execute.

## Four-fetch
1. Diff and commit: the terminal names no branch, head, diff, worktree, output file, or artifacts.
2. Files at the branch tip: no reviewer worktree was created; the local record branch is not reviewer evidence.
3. CI and checks: no gates were reported and no reviewer head exists for a CI check.
4. Numbers against the banked baseline: no performance numbers or board comparison were produced; no baseline changed.

## Source
Fleet run 4563 terminal record and https://junkyard.sh/h/r/XkbBXjQ2j0oe: state=failed, terminal=true, kill_reason=prepare_failed, parse_error and last_stderr="bare fetch failed (fsck timed out (376s))", started_at=2026-12-26T16:00:13.822Z, finished_at=2026-12-26T16:06:31.330Z.

## Finding
The operator-ordered cope check was dispatched as run 4563. Preparation failed before the reviewer ran. This is an execution defect, not a HELD, WEAK, or BROKEN judgement on the gatekeeper's ruling. The audit remains UNJUDGED and must be rerun. No pull request, merge, gate change, anchor change, or vLLM change is ordered.
