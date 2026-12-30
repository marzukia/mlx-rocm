# RULING-4794 — run 4919 terminal reconciliation addendum

ADDENDUM: RULING-4793 remains VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / ESCALATED. The post-terminal branch rewrite does not cure the terminal defects or make the stale head current.

## Evidence read this turn

- Terminal record: the API now shows run 4919 completed and terminal at 05:00:23Z with head 2e8222115e3ceab28ee22cf4f3e1a3c3322a5602, pushed=true, push_verified=true, pr_url=null, and targeted tests fail. The plan cope card begins VERDICT: BROKEN.
- Branch reconciliation: hosted GitHub and the bare mirror both resolve candidate/r242-repeat-control to 1788ce65d3be53150b5f86d18a7b1ec90e0e966f. Issue #1395 comment 8210552335 and issue #1389 comment 8210552745 record a direct fast-forward from 2e822211 to 1788ce65 with the neutral mirror identity and the subject “Rule on run 4919 terminal fidelity.” The terminal head is therefore stale relative to the current branch, and this is the #396 post-terminal branch-rewrite class.
- Diff and checks: the diff from mirror-only base 33b4a1e5463a390790827d67429e27488d3ee26d to head 2e8222115e3ceab28ee22cf4f3e1a3c3322a5602 adds briefs, cards and rulings, but also deletes route-control-4914.py and route-control-4914.sh and modifies qmm.hip. Targeted tests fail with ModuleNotFoundError for mlx.core; the output log contains an unhandled Python exception in interactive mode and stale-context handoff errors; the handoff trigger is context-threshold; the worktree contains untracked .tmp/clean-stop while the API records dirty_at_end=false.
- Numbers against the banked baseline: independent recomputation confirms that the plan’s printed percentages are increment-over-current divided by anchor, not relative total-anchor changes. Autoregressive actual change is -8.805531%, speculative actual change is -79.345809%, and full-board actual change is -35.802048%. A 1.5x result clears five of seven autoregressive faces, but not gemma-4-e4b or nemotron-e4b, and clears no speculative leg. PR #23 remains the only open model pull request at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, open and blocked with zero reviews, five SUCCESS and four SKIPPED checks, and no link-check entry; the record-head commit has zero check runs.
- Peer status: the peer review is held with issues #1393 and #1395 open. Run 4920 is running, run 4921 is queued, and run 4916 remains terminal_pending. No new audit was dispatched; rows and salvage are preserved.

## Ruling

ADDENDUM: RULING-4793 remains VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / ESCALATED under C4, C15, C17 and C22. The post-terminal branch rewrite does not cure the terminal defects or make the stale head current. The operator merge-versus-forced-replacement decision on #1389 remains pending. No force push, history rewrite, merge, deploy, direct database edit, or vLLM change is authorized by this addendum. A fresh audit requires a single current record base, a card-only diff, a working targeted test environment and a faithful terminal record.

## Provenance

Sources read: the orchestrator’s terminal reconciliation message; issue #1395 comment 8210552335 and issue #1389 comment 8210552745; the run’s API record and linked record; local terminal, live, handoff, output and session records; git diff, name-status and refs; the plan cope card and independent arithmetic recomputation; current board manifest and banked-board source; PR #23 and record-head check lookups; the peer’s held-review memory entry; operator msgIds 1587647707512832222 and 1587680242007547957. Cope classes checked: post-terminal branch rewrite, stale number, wrong denominator, unsourced status, self-graded pass, missing terminal fidelity, regime deviation and exactness gate.
