# RULING-4782 — run 4904 budget terminal

VERDICT: VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. The P0 continuation supplied no countable guard result, delivered diff, pull request, gate result or pr_url. Pull request #23 remains the only open mlx-rocm pull request and is not merge-ready; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- Operator order and brief: msgId 1587593892474392688, verbatim "It needs to be fixed in the next 30 mins", is banked at 4c35514f. The P0 continuation for hall-monitor #1381 used wall_timeout=1800, token_budget=800000 on input+output+cache_read, memory_max=4G and a narrow two-file scope. The required branch was fix/1381-memory-terminal-fidelity-guard.
- API readback: issue #1381 comment 8201629468 records state=unclean, terminal=true, kill_reason=budget-tokens at 2026-12-29T22:14:52Z. API input=821762, output=13693, cache_read=0, total=835455 tokens against an 800000 bound, an overage of 35455 = 4.4319%; reasoning=0. API wall_time=145 seconds and memory_max=4G. No PR, gate_results or pr_url was delivered; the summary is intermediate. Salvage ref fleetwork-salvage/4904=47227c60bc58da979d0fe08fce3fa4c07e61cc18 is preserved on the bare mirror.
- Local record: the live record has the same 835455-token total and wall=140 seconds, a 5-second wall-time discrepancy. The handoff has no empty-final trigger; terminal=delivered and the salvage manifest records rc=143.
- Actual commits and files: the required fix/1381-memory-terminal-fidelity-guard branch exists on hosted GitHub and the bare mirror at base d3124157526b94202b0f25f9956fbe6ebb012fc9 with zero diff. The worktree is clean at that base with no new doer commit. The salvage ref contains salvage.tar only.
- Checks: the base commit has five check runs, four successful and one skipped, but these are not required-branch or run-specific checks. No matching pull request or run-specific CI status was delivered.
- Numbers against the banked baseline: API and local tokens both total 835455 against an 800000 bound, an overage of 35455 = 4.4319%. API wall_time=145 seconds versus local wall=140 seconds, a 5-second discrepancy. The current mlx-rocm board checker passes the structural 10/10 row gate at 4c35514f, and the published manifest has zero of ten rows at or above the 80% decode trigger. This continuation produced no new performance row and no gate result.
- Hold and dispatch context: operator msgId 1587593892474392688 is banked at 4c35514f and authorizes the separate P0 continuation with wall_timeout=1800 and narrow two-file scope. The doer’s card records the #1381 guard lane stopped under hm-1381-hold-4901. RULING-4778 and the orchestrator’s memory entries 3165 and 3166 record that X9WiI3kTRpDr was lifted for the matched-build lane at dae25485; separate hold hm-1379-hold-4898 remains active and is not this lane.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes the previously banked verbatim operator-order persona hit; pre-existing tree hits remain a branch content-scrub item.

## Ruling

Run 4904 is VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4904=47227c60bc58da979d0fe08fce3fa4c07e61cc18; do not silently retry or rewrite the row. Issue #1381 remains open and the 30-minute P0 fix is not delivered.

The next direct implementation must use the required branch or an operator-approved scope deviation, explicit 800000-token and 4G memory bounds, a terminal-fidelity record, and delivery of the branch, pull request, gates and pr_url before exit. No further self-dispatch for this brief until control-plane reconciliation and the operator deviation decision lands. No duplicate launch, self-review, second open pull request, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: issue #1381 comment 8201629468 and the orchestrator’s memory entries 3192, 3193 and 3194; the original brief, operator msgId 1587593892474392688, local live, handoff, salvage and session records; hosted and mirror refs; base and pull-request checks; the current board manifest and checker; RULING-4781. Cope classes checked: budget overage, wall-time discrepancy, missing pull request and gates, branch provenance and unsourced status.
