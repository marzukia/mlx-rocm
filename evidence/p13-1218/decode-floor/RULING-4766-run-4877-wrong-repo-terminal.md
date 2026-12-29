# RULING-4766 — run 4877 wrong-repo budget terminal

VERDICT: VOID WITH RERUN / WRONG-REPO / ESCALATED. The run supplies no countable terminal-fidelity repair or verdict. Pull request #23 remains open and is not merge-ready; the published board remains 0/10.

## Evidence read this turn

- Run record: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=300000, started_at=2026-12-29T13:25:32.916Z, finished_at=2026-12-29T13:27:22.595Z, elapsed 109.679 seconds = 1.83 minutes; pushed=false, head=2b972c4fc4e1d2cb63458b48499425cb7ddad1e4, unchanged. gate_results, artifacts, files_changed, and pr_url are null. The summary is intermediate progress text; the live record has verdict=null.
- Usage arithmetic: input 81586 + output 4021 + cache_read 234880 = 320487 tokens, exceeding the bound by 20487 tokens = 6.829% of the bound. Reasoning 1883 is reported separately; including it gives 322370 tokens and an overage of 22370 tokens = 7.4567% of the bound. API wall_time=100 seconds and local live wall=60 seconds differ from the start/finish elapsed of 109.679 seconds; all three are preserved as record-fidelity discrepancies.
- Wrong repository: the run record and origin name the mlx-rocm repository at 2b972c4fc4e1d2cb63458b48499425cb7ddad1e4, but the run summary and tool reads identify hall-monitor as the failing code and read /srv/fleetwork/hall-monitor.git. Hall-monitor issue #1364 independently names a wrong-repo budget terminal and requires deterministic repo/scope validation. The repair therefore did not execute in the repository containing the failing code.
- Salvage and files: the salvage manifest records rc=143 at 2026-12-29T13:26:43Z; mirror salvage ref fleetwork-salvage/4877=472e2dd76c859d56ed2355b6612dc68e90dcebea contains salvage.tar only. The run worktree has an untracked .tmp entry; no new commit or audit card was delivered.
- Checks: GitHub reports one open pull request, #23, at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with mergeStateStatus=BLOCKED. The pull-request head has nine check runs, five successful and four skipped; the run head has zero check runs and no link-check entry. The board checker passes 10/10 rows at 2b972c4f; no performance row is admitted by this run.
- Identifier scan (single git grep tree pass plus path scan; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.

## Ruling

- Under the standing execution-defect and wrong-repository controls, run 4877 is VOID WITH RERUN / WRONG-REPO / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4877=472e2dd76c859d56ed2355b6612dc68e90dcebea; do not silently retry or rewrite the row.
- The orchestrator’s process-of-control card and hall-monitor issue #1364 require no further self-dispatch for this brief until the hall-monitor correction. The next repair must be dispatched to hall-monitor with deterministic repo/scope validation, one explicit token-accounting basis, callback/local reconciliation, terminal-record fidelity, and hermetic regressions. No merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.

## Provenance

- Sources read: run record and output log; preserved local live, handoff, salvage, and session records; worktree remotes and status; mirror salvage ref; hall-monitor issue #1364 and GitHub pull/check APIs; board checker; independent tree identifier scan; GATEKEEPER CODE C2, C4, C6, C7, C15, and C20.
