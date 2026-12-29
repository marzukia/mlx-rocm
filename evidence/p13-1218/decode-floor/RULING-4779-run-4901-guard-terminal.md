# RULING-4779 — run 4901 guard-terminal

VERDICT: VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. The deterministic guard supplied no countable result, required branch, pull request, gate result or pr_url. Pull request #23 remains the only open mlx-rocm pull request and is not merge-ready; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- Original brief: the doer was assigned a narrow hall-monitor #1381 memory/terminal-fidelity guard under RULING-4778 at 967b8dae. The required branch was fix/1381-memory-terminal-fidelity-guard, with memory_max=4G, token_budget=600000 on input+output+cache_read, no wall timeout, focused tests and one pull request. The brief required branch, pull request, gates and pr_url delivery before exit.
- API readback: issue #1381 comment 8200804837 records state=unclean, terminal=true, kill_reason=budget-tokens at 2026-12-29T21:42:18Z. API input=681247, output=4591, cache_read=0, total=685838 tokens against a 600000 bound, an overage of 85838 = 14.3063%; reasoning=0. API wall_time=70 seconds and memory_max=4G. No branch, PR, gate_results or pr_url was delivered; the summary is intermediate. Salvage ref fleetwork-salvage/4901=4f1973e17693e6e0c2f76f45158e425652982c3b is preserved on the bare mirror.
- Local record: the live record has input=621502, output=4396, total=625898 tokens, an overage of 25898 = 4.3163%, and wall=60 seconds. The API/local token-total difference is 59940 tokens, and the wall-time difference is 10 seconds. The handoff records empty-final and the salvage manifest records rc=143; terminal=delivered.
- Actual commits and files: the required fix/1381-memory-terminal-fidelity-guard branch is absent on hosted GitHub and the bare mirror. The existing fix/1379-terminal-fidelity-guard branch remains at base d3124157526b94202b0f25f9956fbe6ebb012fc9 with zero diff; that is a branch-name deviation, not an approved substitute. The worktree is clean at that base with no new doer commit. The salvage ref contains salvage.tar only.
- Checks: the base commit has five check runs, four successful and one skipped, but these are not required-branch or run-specific checks. No matching pull request or run-specific CI status was delivered.
- Numbers against the banked baseline: API tokens exceed the bound by 85838 = 14.3063%; local tokens exceed it by 25898 = 4.3163%. The API/local totals must not be normalized or hidden. The current mlx-rocm board checker passes the structural 10/10 row gate at 967b8dae, and the published manifest has zero of ten rows at or above the 80% decode trigger. This guard run produced no new performance row and no gate result.
- Hold context: RULING-4778 and the orchestrator’s memory entries 3165 and 3166 record that X9WiI3kTRpDr was lifted for the matched-build lane at dae25485. Separate hold hm-1379-hold-4898 remains active and is not this lane. The present terminal is a guard-lane execution failure, not a new performance verdict.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes the previously banked verbatim operator-order persona hit; pre-existing tree hits remain a branch content-scrub item.

## Ruling

Run 4901 is VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4901=4f1973e17693e6e0c2f76f45158e425652982c3b; do not silently retry or rewrite the row. Issue #1381 remains open and the RULING-4778 next-attempt requirements remain unmet.

The next guard attempt must use the required branch or an operator-approved scope deviation, an explicit 4G memory bound, a terminal-fidelity record, and delivery of the branch, pull request, gates and pr_url before exit. No further self-dispatch for this brief until the orchestrator reconciles the terminal-fidelity control plane and the operator deviation decision lands. No duplicate launch, self-review, second open pull request, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: issue #1381 comment 8200804837 and the open issue record; the original brief, local live, handoff, salvage and session records; hosted and mirror refs; base and pull-request checks; the current board manifest and checker; RULING-4778 and the orchestrator’s memory entries 3165, 3166 and 3169. Cope classes checked: budget overage, API/local accounting discrepancy, empty final, missing required branch, unsourced status and branch provenance.
