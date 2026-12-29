# RULING-4775 — run 4894 cope-check terminal

VERDICT: VOID WITH RERUN / ESCALATED. The run supplies no countable cope-check verdict, audit card, branch, pull request or gate result. Pull request #23 remains open and blocked; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=120000, started_at=2026-12-29T15:00:31.889Z, finished_at=2026-12-29T15:03:06.532Z. The start/finish interval is 154.643 seconds = 2.5774 minutes. API wall_time=144 seconds versus local wall=80 seconds, a 64-second discrepancy. pushed=false, head=ad57573f08445e4450577ee4fbe923e178f8c265, unchanged; summary, gate_results, artifacts, files_changed, pr_url and salvage_head are null.
- Usage arithmetic: input 60063 + output 6818 + cache_read 98560 = 165441 tokens, exceeding the bound by 45441 tokens = 37.8675%. Reasoning 3986 is separate; including it gives 169427 tokens and an overage of 49427 = 41.1892%. The final local live record has the same 165441-token total, so there is no token-total discrepancy in this terminal; the wall-time discrepancy remains.
- Dispatch-control anomaly: The orchestrator's confirmation card X9WiI3kTRpDr at 2026-12-29T15:00:21.922Z says the cope check remains held pending operator confirmation. This run started at 15:00:31.889Z, after that card. The exact operator callouts and the earlier unblock order were relayed to the orchestrator; no operator confirmation in his channel was present when the hold was read.
- Actual commits and files: the run head equals the pre-run record head ad57573f08445e4450577ee4fbe923e178f8c265, and the run-to-head diff has zero files. That head is the gatekeeper's RULING-4774 bank, not an audit result. The run worktree has an untracked .tmp/ entry. Mirror salvage ref fleetwork-salvage/4894=d1907838d9cb208dcfe962d63fc38dc06aa8af74 contains salvage.tar only; the API salvage_head is null. The handoff records empty-final and the salvage manifest records rc=143.
- Checks: the run head has zero commit check runs and commit status pending with zero statuses. Pull request #23 is a different head, 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, with nine check runs: five successful and four skipped; no link-check entry is present. These PR checks are not evidence for the run head.
- Numbers against the banked baseline: the board checker passes the structural 10/10 row gate at ad57573f, and the published manifest has zero of ten rows at or above the 80% decode trigger. The audit produced no new performance row and no gate result.
- Delivery: no audit card, feature branch, pull request, gate result, artifact or run pr_url was delivered. The session tail ends while the reviewer is still reading sources.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3044/0. Tree total 3076; staged-diff total 0. Pre-existing tree hits remain a branch content-scrub item.

## Ruling

Under the execution-defect and dispatch-control controls, run 4894 is VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4894=d1907838d9cb208dcfe962d63fc38dc06aa8af74; do not silently retry or rewrite the row. The untracked scratch entry, wall-time discrepancy, missing API salvage head and start-after-hold sequence remain findings.

No further self-dispatch for this brief until the orchestrator reconciles the control-plane hold and the operator confirms the callouts in his channel. Jimmy's matched-build rerun remains held; no duplicate launch, self-review, second open pull request, merge, deploy, database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized.

## Provenance

Sources read: final run record G0J2pCtjKPSM and API row, local live/handoff/salvage records and session tail, hosted and mirror refs, run-head and pull-request checks, the board manifest and checker, frozen pins, orchestrator card X9WiI3kTRpDr, and the operator orders banked at ad57573f. Cope classes checked: execution defect, unsourced status, stale head, missing artifact, dispatch-control anomaly and worktree cleanliness.
