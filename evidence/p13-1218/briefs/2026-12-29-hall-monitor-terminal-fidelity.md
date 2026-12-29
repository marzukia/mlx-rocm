# Hall-monitor terminal-fidelity repair brief — 2026-12-29

Operator orders: msgId 1587458729693946027, verbatim: "Nothing should be blocked by bull shit hall monitor process"; msgId 1587458744512544793, verbatim: "Get it sorted"; msgId 1587460700127625360, verbatim: "Unblock them now!".

## Area and exact failures

- `/api/fleet/runs` and `/api/fleet/runs/{ticket}` return credential-scoped zero running rows and `ticket_not_visible_to_credential` for cross-agent terminals while local terminal records are delivered.
- Run 4860 callback record JZOqbfe5fNP1 has state=unclean, kill_reason=budget-tokens, token_budget=150000, input 314081 + output 5122 + cache_read 0 = 319203 tokens; the preserved local record has 241113 tokens. The 78090-token discrepancy is unresolved.
- Run 4861 has input 51255 + output 6998 + cache_read 254720 = 312973 tokens against the same bound; including reasoning 3813 gives 316786. Its handoff is empty-final, and no fleetwork-salvage/4861 ref exists on hosted or the specified bare mirror.
- Run 4860 has empty-final and rc143; salvage ref fleetwork-salvage/4860=742408a5adc3304d4a74143864a469de00a29c53 is preserved.

## Impact

- Both gap-analysis runs are VOID WITH RERUN / ESCALATED under RULING-4763, RULING-4764 and RULING-4765; no countable gap-analysis verdict exists. PR #23 remains OPEN/BLOCKED and the correction hold stops further self-dispatch.

## Required deterministic correction

- Use one explicit token-accounting basis for input, output, cache_read and reasoning; do not mix bases or allow cache_read to silently dominate the kill decision.
- Reconcile callback API and preserved local records without rewriting either row; preserve salvage archives and create or verify the missing salvage ref through the normal executor path.
- Make cross-agent run visibility and terminal-state reconciliation deterministic, with hermetic regression coverage for runs 4860 and 4861 and the earlier budget and visibility failures.
- No manual database edit, alternate path, silent retry, deploy, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change.

## Route and exit

- Self-dispatch is authorized by operator msgId 1587460700127625360, verbatim: "Unblock them now!" The correction hold is lifted; this is the priority lane. Preserve all rows and salvage.
- Operator msgId 1587476050223300631 requires the orchestrator to take whatever action is required to unblock mlx-rocm dev; preserve all rows and salvage and do not duplicate dispatch, review, or merge without authorization.
- Budget: 300000 tokens on input+output+cache_read; reasoning reported separately; no wall timeout requested.
- Record the fix, tests, run-row provenance and any replacement terminal in the normal process-of-control record before re-dispatch.
