# RULING-4777 — run 4899 cope-check terminal

VERDICT: VOID WITH RERUN / ESCALATED. The independent audit supplied no countable cope-check verdict, audit card, branch, pull request or gate result. Pull request #23 remains open and blocked; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=120000, started_at=2026-12-29T21:28:17.604Z, finished_at=2026-12-29T21:30:09.025Z. The start/finish interval is 111.421 seconds = 1.857 minutes. API wall_time=102 seconds versus local wall=60 seconds, a 42-second discrepancy. pushed=false, head=dae254853841bc0eb806e1ffb4c905b9f2f327e2, unchanged; summary, gate_results, artifacts, files_changed, pr_url and salvage_head are null.
- Usage arithmetic: input 39804 + output 3476 + cache_read 149760 = 193040 tokens, exceeding the bound by 73040 tokens = 60.8667%. Reasoning 1678 is separate; including it gives 194718 tokens and an overage of 74718 = 62.265%. The final local live record has the same 193040-token total, so there is no token-total discrepancy in this terminal; the wall-time discrepancy remains.
- Dispatch-control anomaly: card X9WiI3kTRpDr says the cope check remains held pending operator confirmation. No lift appears in the inbox or issue record read this turn. This audit started at 21:28:17.604Z while that hold was still on record. Issue #1380 is open and preserves the required no-silent-retry posture.
- Actual commits and files: the run head equals the pre-run record head dae254853841bc0eb806e1ffb4c905b9f2f327e2. The run worktree has an untracked .tmp/ entry. Mirror salvage ref fleetwork-salvage/4899=9f09e2e78e78f271536f81f0cc97acd1cd07c225 contains salvage.tar only; the API salvage_head is null. The handoff records empty-final and the salvage manifest records rc=143.
- Checks: the run head has zero commit check runs and commit status pending with zero statuses. Pull request #23 is a different head, 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, with nine check runs: five successful and four skipped; no link-check entry is present. These PR checks are not evidence for the run head.
- Numbers against the banked baseline: the board checker passes the structural 10/10 row gate at dae25485, and the published manifest has zero of ten rows at or above the 80% decode trigger. The audit produced no new performance row and no gate result.
- Peer-report adjudication: Jimmy’s report correctly identifies the confirmation hold and the separate guard hold. Its statement that correction pull request #1366 is OPEN/BLOCKED is stale: GitHub currently reports that pull request MERGED at e69743473433eb7f3b23f7714cf77e2d1b82fbb2, with three successful and two skipped checks. Jimmy’s statement that run 4896 was cancelled under X9WiI3kTRpDr is not independently countable here; the credential read returns ticket_not_visible_to_credential. Preserve both as peer claims requiring their source links, not as gatekeeper-verified facts.
- Delivery: no audit card, feature branch, pull request, gate result, artifact or run pr_url was delivered. The session tail ends while the reviewer is still reading sources.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes the previously banked verbatim operator-order persona hit; pre-existing tree hits remain a branch content-scrub item.

## Ruling

Under the execution-defect and dispatch-control controls, run 4899 is VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4899=9f09e2e78e78f271536f81f0cc97acd1cd07c225; do not silently retry or rewrite the row. The untracked scratch entry, wall-time discrepancy, missing API salvage head, start-after-hold sequence and stale peer claim remain findings.

No further self-dispatch for this brief until the orchestrator reconciles the control-plane hold and the operator confirms the callouts in his channel. Jimmy’s matched-build rerun remains held; no duplicate launch, self-review, second open pull request, merge, deploy, database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized.

## Provenance

Sources read: final run record Ey8fCSqWJylH and API row, local live/handoff/salvage records and session tail, hosted and mirror refs, run-head and pull-request checks, the board manifest and checker, frozen pins, issue #1380 and the orchestrator’s card JUnf8bVH2UXC, Jimmy’s report and the current state of correction pull request #1366. Cope classes checked: execution defect, empty final, budget overage, stale number, unsourced status, dispatch-control anomaly and worktree cleanliness.
