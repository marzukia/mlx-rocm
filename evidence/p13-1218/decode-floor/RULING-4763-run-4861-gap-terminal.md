# RULING-4763 — gap-analysis run 4861 terminal

VERDICT: VOID WITH RERUN / ESCALATED. The run supplies no countable gap-analysis verdict. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=150000, wall_time=144 seconds, pushed=false, and head=b5ed14bd9f831d2e218fa87918954a2037dc2043, exactly the pre-run record head. gate_results, artifacts, files_changed, and pr_url are null. The summary field is an intermediate progress statement, not a delivered verdict; the handoff records empty-final and the live record has verdict=null.
- Usage arithmetic: input 51255 + output 6998 + cache_read 254720 = 312973 tokens, exceeding the bound by 162973 tokens = 108.6487% of the bound. Reasoning 3813 is reported separately; including it gives 316786 tokens and an overage of 166786 tokens = 111.1907% of the bound. The two accounting bases are stated separately, not mixed.
- Execution and salvage: the salvage manifest records rc=143 at 2026-12-29T09:14:07Z; the output log records a stop-sigterm timeout followed by SIGABRT. A local salvage.tar of 2657587200 bytes and an untracked .tmp directory remain. No fleetwork-salvage/4861 ref exists on hosted or the specified local bare mirror, so durable ref preservation is incomplete.
- Actual tree and files: hosted and the specified local bare mirror both read b5ed14bd9f831d2e218fa87918954a2037dc2043; the run head is unchanged and no audit card or new commit was delivered. The run worktree contains only the untracked .tmp entry.
- Checks: GitHub reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED. The run-head check API returns zero check runs and no link-check entry. The board checker passes 10/10 rows at b5ed14bd; no performance row is admitted by this run.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.
- Delivery: no audit card, run pr_url, gate result, or artifact was delivered. The run did not produce the requested side-by-side gap analysis.

## Ruling

- Under the standing execution-defect control, the budget kill, empty final, missing verdict, missing delivered card, and incomplete salvage-ref preservation make run 4861 VOID WITH RERUN / ESCALATED. Preserve the run row and the local salvage archive; do not silently retry or claim a salvage ref that does not exist.
- The repeated failure is escalated to the orchestrator. The next brief must use a narrower source set, resolve the actual reference checkout before reading it, and state one consistent token-accounting basis. No new self-dispatch is made while the correction hold stands.
- No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: run record and output log; preserved live, handoff, salvage, and session records; hosted and local bare-mirror ref readbacks; GitHub pull/check APIs; frozen pin tables; board checker; GATEKEEPER CODE C4, C7, C15, and C20.
