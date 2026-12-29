# RULING-4768 — run 4884 correction terminal

VERDICT: VOID WITH RERUN / ESCALATED. The run supplies no countable correction, branch, pull request, or verdict. The mlx-rocm pull request remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run evidence: the credential-visible run API returns ticket_not_visible_to_credential, so the preserved local record and the orchestrator’s terminal card are the sources. The live record has input 1262651 + output 15350 + cache_read 0 = 1278001 tokens, reasoning 0, verdict=null, and wall=180 seconds = 3 minutes. The run brief states token_budget=1200000; the overage is 78001 tokens = 6.5001% of the bound. The handoff records empty-final; the salvage manifest records rc=143 at 2026-12-29T13:50:44Z.
- Actual commits and files: the run head is 9e7226c5dc54d536e6f77eca3764568cf6d3e267, exactly hall-monitor main. The required branch fix/1364-terminal-fidelity-budget is absent on hosted and the bare mirror, and no matching open pull request exists. The run worktree has no porcelain changes. Hall-monitor salvage ref fleetwork-salvage/4884=bbb968a42d88e74b5f84b37dd6af83b35c4816dc contains salvage.tar only; it is preserved and is not a delivered correction.
- Checks: the hall-monitor main check API returns five check runs, four successful and one skipped. There are no correction-branch check runs because no correction branch or pull request was created; no link-check entry was delivered for the run. The mlx-rocm board checker passes 10/10 rows at f362b181; no hall-monitor repair row or performance result was delivered.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.
- Delivery: no correction commit, branch, pull request, run pr_url, gate result, or artifact was delivered. The run did not produce the required deterministic repo/scope validation, one explicit token-accounting basis, callback/local reconciliation, terminal-record fidelity, or hermetic regressions.

## Ruling

- Under the standing execution-defect control, the budget overage, empty final, and missing branch, pull request, and verdict make run 4884 VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4884=bbb968a42d88e74b5f84b37dd6af83b35c4816dc; do not silently retry or rewrite the row.
- The orchestrator’s terminal card tX9ffy4ZMCCM and hall-monitor issue #1364 require no further self-dispatch for this brief until the hall-monitor correction. The next correction must create its branch from verified main, implement the narrow deterministic repo/scope validation, one explicit token-accounting basis, callback/local reconciliation, terminal-record fidelity, and hermetic regressions, then open a pull request and record its URL before exit. No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: preserved local live, handoff, salvage, session, and run-brief records; the orchestrator’s terminal card tX9ffy4ZMCCM; hall-monitor issue #1364 and GitHub pull/check APIs; hosted and bare-mirror refs and ancestry checks; mlx-rocm board checker; independent tree identifier scan; GATEKEEPER CODE C2, C4, C6, C7, C15, and C20.
