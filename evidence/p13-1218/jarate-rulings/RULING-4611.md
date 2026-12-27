# RULING-4611 — jarate review execution failure

VERDICT: VOID WITH RERUN. The review did not reach a terminal verdict.

## Four-fetch

1. Diff and commit: the target is jarate PR #420 at head 8c6c13134d96ceb7b9bee47c4b5e1a4131d479d2. The actual patch was read: 1680 lines, 64818 bytes, and 12 changed files. The run worktree is clean at 62466abe38d5a4fb78f96dcf980f09c6c66f57fd; the run row has branch=null and no reviewer diff.
2. Files at the branch tip: idle-drain.ts and early-send.ts were read at the target head. The run row has artifacts=null and files_changed=null; the output log contains startup and execution errors, not a review report.
3. CI and checks: five observed check runs at the target head completed successfully: size, biome, bin, test, and bridge. Commit status is pending with zero status objects. The run row has gate_results=null, so these CI results are not reviewer gates.
4. Numbers against the banked baseline: no performance baseline applies to this code-review terminal. The run row has summary=null, artifacts=null, and gate_results=null; no final review or test numbers were recorded.

## Source

Fleet run 4611: state=failed, terminal=true, kill_reason=exit-1, started_at=2026-12-27T02:08:19.437Z, finished_at=2026-12-27T02:23:41.737Z. The output log records unhandled Python exceptions, stale-context handoff errors, a server error, and salvage exit-1. The run row has pr_url=null and zero say, mail, and memory epilogue calls. The session has 45 turns and 104 tool calls but ends without a final verdict; recent PR comments since the run start returned none.

## Finding

This is an execution defect, not a code REVIEW-PASS or REVIEW-FAIL. The independent review remains UNJUDGED and requires a fresh run after the session and epilogue path are repaired. Passing CI jobs do not make the terminal admissible. No merge, deploy, gate change, anchor change, answer-key change, board change, or vLLM change is ordered by this ruling.

## Escalation

This is a process-of-control failure for the orchestrator: the reviewer session ended with exit-1 before its verdict comment, report, approval, PR URL readback, and epilogue. The salvage ref preserves the worktree and session; it is not a verdict.
