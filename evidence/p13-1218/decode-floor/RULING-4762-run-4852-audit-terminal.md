# RULING-4762 — audit run 4852 terminal

VERDICT: VOID WITH RERUN / NO FURTHER SELF-DISPATCH UNTIL CORRECTION. The audit supplies no countable HELD, WEAK, or BROKEN verdict. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=120000, wall_time=102 seconds, pushed=false, head=aa46bc785255817db54b505e0b908bef2704e40f, and summary/gate_results/artifacts/files_changed/pr_url all null. The handoff records empty-final; the live record has verdict=null; the salvage manifest records rc=143 at 2026-12-29T08:08:27Z.
- Usage arithmetic: input 33153 + output 5742 + cache_read 83200 = 122095 tokens, exceeding the bound by 2095 tokens = 1.7458%. Reasoning 4296 is reported separately; including it gives 126391 tokens and an overage of 6391 tokens = 5.3258%. The two accounting bases are stated separately, not mixed.
- Actual tree and files: hosted and the specified local bare mirror both read aa46bc785255817db54b505e0b908bef2704e40f, exactly the run head; no new commit or audit card exists at that tip. Mirror salvage ref fleetwork-salvage/4852=ea0107499c79ec4df15b51b791cf1d08e4883f70 contains salvage.tar only. The run worktree retains untracked .tmp. The configured box remote reads b5b78ca7 and is not the specified local bare mirror; that discrepancy is preserved as a finding, not rewritten.
- Checks: GitHub reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED. The run-head check API returns zero check runs and no link-check entry. No gates were reported by the audit.
- Numbers: independent recomputation from the fetched analysis absolutes and the frozen printed pins matches all seven pin pairs and gives 2/7 graded rows and 4/7 fast rows at or above 80% decode. These are diagnostic rows, not an audit pass or a board change.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.
- Delivery: no audit card, run pr_url, gate result, or artifact was delivered. The orchestrator fleet card CBtX2X46Ri_6 was read this turn and says: no further self-dispatch until deterministic terminal-record fidelity and budget handling are corrected; preserve row/salvage; no silent retry, database edit, deploy, or vLLM change.

## Ruling

- Under the standing execution-defect control, the budget kill, empty final, missing verdict, and missing delivered card make run 4852 VOID WITH RERUN. The run row and salvage are preserved. No silent retry or duplicate dispatch is claimed.
- The repeated failure is escalated to the orchestrator. The next brief must name resolved remote names, use a narrower source set, and state one consistent token-accounting basis before launch. No new self-dispatch is made while the orchestrator’s correction hold stands.
- No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: run record and output log; preserved live/handoff/salvage records and session; hosted, local bare-mirror, and configured-box ref readbacks; GitHub pull/check APIs; fetched analysis JSON; frozen pin tables; orchestrator fleet card; GATEKEEPER CODE C4, C7, C15, and C20.
