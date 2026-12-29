# RULING-4772 — cope-check run 4887 budget terminal

VERDICT: VOID WITH RERUN / ESCALATED. The cope check supplies no countable HELD, WEAK, or BROKEN verdict or delivered audit card. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=180000, started_at=2026-12-29T14:29:38.868Z, finished_at=2026-12-29T14:32:09.575Z, wall_time=141 seconds; pushed=false, head=d4f36637af47a2578e0f108d891929d37314f4c2, unchanged. summary, gate_results, artifacts, files_changed, and pr_url are null.
- Usage arithmetic: API input 87078 + output 10248 + cache_read 249600 = 346926 tokens, exceeding the bound by 166926 tokens = 92.7367% of the bound. API reasoning 6335 is reported separately; including it gives 353261 tokens and an overage of 173261 tokens = 96.2561% of the bound. The preserved local snapshot has input 77052 + output 8699 + cache_read 170240 = 255991 tokens, exceeding the bound by 75991 tokens = 42.2172%; local reasoning 5568 is separate, and including it gives 261559 tokens and an overage of 81559 tokens = 45.3106% of the bound. The total difference is 90935 tokens. API wall_time=141 seconds versus local wall=100 seconds is a 41-second discrepancy; start/finish stamps span 150.707 seconds = 2.51 minutes.
- Actual commits and files: the run head is d4f36637af47a2578e0f108d891929d37314f4c2, exactly the pre-run record head. Mirror salvage ref fleetwork-salvage/4887=146b116f61b245cb2f36581b64d26dbd50c75379 contains salvage.tar only; it is preserved and is not a delivered verdict. The run worktree has an untracked .tmp entry; no new commit or audit card was delivered.
- Checks: GitHub reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED. The pull-request head has nine check runs, five successful and four skipped; the record head has zero check runs and no link-check entry. The board checker passes 10/10 rows at d4f36637; no performance row is admitted by this cope check.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3044/0. Tree total 3076; staged diff 0.
- Delivery: no audit card, run pr_url, gate result, or artifact was delivered. The cope check did not produce the requested HELD, WEAK, or BROKEN verdict.

## Ruling

- Under the standing execution-defect control, the budget kill, empty final, missing verdict, and missing delivered card make run 4887 VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4887=146b116f61b245cb2f36581b64d26dbd50c75379; do not silently retry or rewrite the row.
- The repeated failure is escalated to the orchestrator. The next cope check must use a narrower source set, resolve the actual reference checkout before reading it, state one explicit token-accounting basis, and deliver its card and run pr_url before exit. No in-run CI wait or inbox loop is permitted. No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: run record and output log; preserved local live, handoff, salvage, and session records; hosted and local bare-mirror ref readbacks; GitHub pull/check APIs; frozen pin tables; board checker; independent tree identifier scan; GATEKEEPER CODE C2, C4, C6, C7, C15, and C20.
