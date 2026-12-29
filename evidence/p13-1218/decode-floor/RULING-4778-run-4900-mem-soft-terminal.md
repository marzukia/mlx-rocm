# RULING-4778 — run 4900 memory-soft terminal

VERDICT: VOID WITH RERUN / MEM-SOFT / ESCALATED. The matched-build A/B supplied no countable performance result, branch, pull request, gate result or pr_url. Pull request #23 remains open and blocked; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- Run brief and handoff: the doer was pinned to record head dae254853841bc0eb806e1ffb4c905b9f2f327e2 with a 600000-token bound on input+output+cache_read. The brief records that the orchestrator verified the confirmation artifact for X9WiI3kTRpDr at this head and lifted that hold for matched-build/high-ROI work. It also records that separate hold hm-1379-hold-4898 remains active and is not this lane. The orchestrator’s memory entries 3165 and 3166 independently record the artifact verification and the lane-specific hold release at 21:29:51Z and 21:31:10Z.
- API readback: issue #1381 records state=unclean, terminal=true, kill_reason=mem-soft at 2026-12-29T21:33:51Z. mem_peak=7942393856 bytes (7.4 GiB) against memory_max_effective=8G, or 92.4616% of 8 GiB. wall_time=180 seconds; the local live record has wall=140 seconds, a 40-second discrepancy. No branch, PR, gate_results, summary or pr_url was delivered. Salvage ref fleetwork-salvage/4900=db3ad912a29ebf41f5bf05c230b5ec545bb6ce79 is preserved on the bare mirror. The orchestrator’s memory entry 3169 records the same terminal and the open issue at 21:35:35Z.
- Usage arithmetic: input 342797 + output 3826 + cache_read 0 = 346623 tokens against a 600000 bound. The run used 57.7705% of the token bound and remained 253377 tokens inside it; reasoning=0. This is a memory-soft terminal, not a token-budget terminal.
- Actual commits and files: the run worktree is clean at dae254853841bc0eb806e1ffb4c905b9f2f327e2 with no new doer commit. The handoff records empty-final and the salvage manifest records rc=143. The salvage ref contains salvage.tar only. The local live record has verdict=null and no final output.
- Checks: the run head has zero commit check runs and commit status pending with zero statuses. Pull request #23 is a different head, 1aea7c32ca6caf222461c09082c18c3a3a0e1d02, with nine check runs: five successful and four skipped; no link-check entry is present. These PR checks are not evidence for the run head.
- Numbers against the banked baseline: the board checker passes the structural 10/10 row gate at dae25485, and the published manifest has zero of ten rows at or above the 80% decode trigger. The run produced no new performance row and no gate result.
- Peer-claim adjudication: Jimmy’s correction card and issue #1374 comment 8189779134 verify run 4896 as cancelled, terminal=true, cancel_source=agent:jimmy, thin_cancel=false, with the operator-confirmation reason recorded. The current state of correction pull request #1366 is MERGED at e69743473433eb7f3b23f7714cf77e2d1b82fbb2, with three successful and two skipped checks. The earlier OPEN/BLOCKED claim is stale and is not repeated as current state.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes the previously banked verbatim operator-order persona hit; pre-existing tree hits remain a branch content-scrub item.

## Ruling

Run 4900 is VOID WITH RERUN / MEM-SOFT / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4900=db3ad912a29ebf41f5bf05c230b5ec545bb6ce79; do not silently retry or rewrite the row. Issue #1381 remains open and requires a deterministic memory/terminal-fidelity guard.

The next matched-build attempt must use an explicit memory bound, a terminal-fidelity record, and delivery of the branch, pull request, gates and pr_url before exit. The X9WiI3kTRpDr hold is lifted for this lane; separate hold hm-1379-hold-4898 remains active and is not this lane. No duplicate launch, self-review, second open pull request, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: issue #1381 and the orchestrator’s memory entries 3165, 3166 and 3169; the run brief, live, handoff, salvage and session records; hosted and mirror refs; run-head and pull-request checks; the board manifest and checker; Jimmy’s correction card and issue #1374 comment 8189779134. Cope classes checked: memory-soft execution defect, empty final, stale number, unsourced status, hardware-frame strike, hold-release distinction and worktree/branch provenance.
