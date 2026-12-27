# RULING-4590 — pr-check prepare failure

VERDICT: VOID WITH RERUN. The fresh PR review did not execute.

## Four-fetch
1. Diff and commit: the terminal names no branch, head, diff, worktree, output file, or artifacts.
2. Files at the branch tip: no reviewer worktree exists.
3. CI and checks: no gates were reported and no reviewer head exists for a CI check.
4. Numbers against the banked baseline: no performance numbers or board comparison were produced.

## Source
Fleet run 4590 terminal record: state=failed, terminal=true, kill_reason=prepare_failed, started_at=2026-12-26T20:34:06.057Z, finished_at=2026-12-26T20:36:46.179Z. The parse error names refs/heads/cope/1219b.lock with badRefContent and invalid sha1 pointers for candidate/r263v2-release-toggle, candidate/r268-record-bank-20261224, and candidate/r268-wheel-checks-20261224.

## Finding
The mandatory fresh pr-check for PR #23 did not run. This is an execution defect, not a PR verdict. The doer's subsequent lint fix at 79920a1b does not clear the prepare failure or the frozen exactness mismatch. No re-dispatch until the prepare path is verified; no merge, gate, anchor, answer-key, board, or vLLM change.
