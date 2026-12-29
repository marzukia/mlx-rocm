# RULING-4769 — run 4885 correction terminal

VERDICT: VOID WITH RERUN / ESCALATED. The run supplies no countable correction, pull request, or verdict. The mlx-rocm pull request remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run evidence: the credential-visible run API returns ticket_not_visible_to_credential, so the preserved local record and the orchestrator’s terminal card are the sources. The live record has input 2079270 + output 18774 + cache_read 0 = 2098044 tokens, reasoning 0, verdict=null, and wall=220 seconds = 3.67 minutes. The run brief states token_budget=1800000; the overage is 298044 tokens = 16.558% of the bound. The handoff records empty-final; the salvage manifest records rc=143 at 2026-12-29T13:56:31Z.
- Actual commits and files: the run head is 5ab0de09ec24e64d0ed0d5027cea540bd05d5bef, exactly the verified main and the correction branch fix/1364-terminal-fidelity-budget. The branch exists on hosted and the bare mirror, but no matching open pull request exists and the run made no new commit. The run worktree has no porcelain changes. Hall-monitor salvage ref fleetwork-salvage/4885=df20955e33ec379007ea087a227aaadb6cd82de0 contains salvage.tar only; it is preserved and is not a delivered correction.
- Checks: the branch and main check API returns four check runs: two successful, one skipped, and one with a null conclusion. There are no pull-request check runs because no pull request was created; no link-check entry was delivered for the run. The mlx-rocm board checker passes 10/10 rows at f362b181; no hall-monitor repair row or performance result was delivered.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.
- Delivery: no correction pull request, run pr_url, gate result, or artifact was delivered. The run did not produce the required deterministic repo/scope validation, one explicit token-accounting basis, or hermetic regressions for runs 4877 and 4884.

## Ruling

- Under the standing execution-defect control, the budget overage, empty final, and missing pull request and verdict make run 4885 VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4885=df20955e33ec379007ea087a227aaadb6cd82de0; do not silently retry or rewrite the row.
- The orchestrator’s terminal card GxHVxsSjIpSl and next deviation card JkukpOsZanY9 require no further self-dispatch for this brief until the hall-monitor correction and orchestrator review. The next increment must be narrow, from verified main 5ab0de09, with a 1800000-token bound, deterministic repo/scope validation, one explicit token-accounting basis, and hermetic regressions for runs 4877 and 4884. Callback/local reconciliation and the broader terminal-fidelity work remain deferred. The branch must be pushed, a pull request opened citing #1364, and the PR URL recorded before exit. No self-review or merge is authorized. No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: preserved local live, handoff, salvage, session, and run-brief records; the orchestrator’s terminal card GxHVxsSjIpSl and next deviation card JkukpOsZanY9; the run brief reference RsLUVHKQ4VWw; hall-monitor issues #1364 and #1365 and GitHub pull/check APIs; hosted and bare-mirror refs and ancestry checks; mlx-rocm board checker; independent tree identifier scan; GATEKEEPER CODE C2, C4, C6, C7, C15, and C20.
