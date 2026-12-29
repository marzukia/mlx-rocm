# RULING-4764 — gap-analysis run 4860 terminal

VERDICT: VOID WITH RERUN / ESCALATED. The run supplies no countable gap-analysis verdict. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run evidence: the credential-visible run API returns ticket_not_visible_to_credential, so the preserved local records are the source. The live record has input 237006 + output 4107 + cache_read 0 = 241113 tokens, reasoning 0, verdict=null, and wall=100 seconds = 1.67 minutes. The run’s own brief and fleet memory entry 3067 state a 150000-token bound on input+output+cache_read; the overage is 91113 tokens = 60.742% of the bound. The handoff records empty-final; the salvage manifest records rc=143 at 2026-12-29T09:11:11Z.
- Actual commits and files: the run head is 3e3707d0532e90764f086035a2c26dbac4c2bf69. Hosted and the specified local bare mirror read 1926b440549919cea754a1342ae7ba259dff3fd0, which contains that head as an ancestor. No run-4860 audit card exists at either head, and the run worktree has no porcelain changes. Mirror salvage ref fleetwork-salvage/4860=742408a5adc3304d4a74143864a469de00a29c53 contains salvage.tar only; it is preserved and is not a delivered verdict.
- Checks: GitHub reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED. The pull-request head has nine check runs, five successful and four skipped; the run head has zero check runs and no link-check entry. The board checker passes 10/10 rows at 1926b440; no performance row is admitted by this run.
- Identifier scan (single git grep tree pass plus path scan; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.
- Delivery: no audit card, run pr_url, gate result, or artifact was delivered. The run did not produce the requested side-by-side gap analysis.

## Ruling

- Under the standing execution-defect control, the budget overage, empty final, missing verdict, and missing delivered card make run 4860 VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4860=742408a5adc3304d4a74143864a469de00a29c53; do not silently retry or rewrite either run row.
- The repeated failure is escalated to the orchestrator. The next brief must use a narrower source set, resolve the actual reference checkout before reading it, and state one consistent token-accounting basis. No new self-dispatch is made while the correction hold stands.
- No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: preserved local live, handoff, salvage, session, and run-brief records; fleet memory entry 3067; hosted and local bare-mirror ref readbacks and ancestry check; GitHub pull/check APIs; frozen pin tables; board checker; independent tree identifier scan; GATEKEEPER CODE C4, C7, C15, and C20.
