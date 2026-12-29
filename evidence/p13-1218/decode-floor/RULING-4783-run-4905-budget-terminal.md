# RULING-4783 — run 4905 budget terminal

VERDICT: VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. The fresh review supplied no countable review verdict, gate result or pr_url. Pull request #1383 remains open and unmerged; pull request #23 remains the only open mlx-rocm pull request and is not merge-ready; the published board remains 0/10 at the decode trigger.

## Evidence read this turn

- API readback: issue #1381 comment 8201869217 and the orchestrator’s memory entries 3199 and 3200 record state=unclean, terminal=true, kill_reason=budget-tokens at 2026-12-29T22:20:20Z. API input=856108, output=9549, cache_read=0, total=865657 tokens against an 800000 bound, an overage of 65657 = 8.2071%; reasoning=0. API wall_time=128 seconds; the local live record has wall=120 seconds, an 8-second discrepancy. mem_peak=359477248 bytes against memory_max=4G and effective=4G, so this is not a memory-soft terminal. No branch, gate_results, review verdict or pr_url was delivered by the run; the summary is intermediate. Salvage ref fleetwork-salvage/4905=63ab48ba8b4e49be776071998e92cff646bc65fe is preserved on the bare mirror.
- Actual commits and files: the orchestrator’s direct fix created fix/1381-memory-terminal-fidelity-guard at b99cf57db9b8e2dd3834025d234416746ba5bde7 with the commit “fix: align budget terminal token basis”. The review worktree is clean at that head with no new review commit. The salvage ref contains salvage.tar only. PR #1383 remains open at b99cf57db9b8e2dd3834025d234416746ba5bde7 and unmerged; the run did not deliver a new branch, gate result, review verdict or pr_url.
- Checks: PR #1383 has five check runs: lint-and-check FAILURE, size SUCCESS, main-root-guard SUCCESS, doc-drift SKIPPED and auto-tag SKIPPED. No link-check entry is present. These are pull-request checks, not a passed review or a gauntlet result.
- Numbers against the banked baseline: API and local tokens both total 865657 against an 800000 bound, an overage of 65657 = 8.2071%. API wall_time=128 seconds versus local wall=120 seconds, an 8-second discrepancy. mem_peak=359477248 bytes against a 4G effective cap. The current mlx-rocm board checker passes the structural 10/10 row gate at 78d582ab, and the published manifest has zero of ten rows at or above the 80% decode trigger. This review produced no new performance row and no gate result.
- Dispatch context: operator msgIds 1587599529585410141 and 1587599570295324815 are banked verbatim. The orchestrator’s memory entry 3201 records the doer run 4907 dispatched through the doer’s own key with token_budget=2000000 for PR #1383 at b99cf57d; run 4906 remains cancelled as an invalid self-review. PR #1383 CI lint-and-check failed in test_verified_noop_reexecs_and_survives and is tracked for repair. Run 4907 started at 22:34:41.421Z with wall_timeout=1800 and memory_max=4G and has no terminal record at the latest read.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3045/0. Tree total 3077; staged-diff total 0. The tree count includes the previously banked verbatim operator-order persona hit; pre-existing tree hits remain a branch content-scrub item.

## Ruling

Run 4905 is VOID WITH RERUN / BUDGET-TOKENS / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4905=63ab48ba8b4e49be776071998e92cff646bc65fe; do not silently retry or rewrite the row. Issue #1381 remains open and PR #1383 remains open with a failing lint-and-check. A narrower continuation and an operator deviation decision are required, followed by a fresh peer review.

No duplicate launch, self-review, second open pull request, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: issue #1381 comment 8201869217 and the orchestrator’s memory entries 3199, 3200 and 3201; the run live, handoff, salvage and session records; hosted and mirror refs; PR #1383 and its checks; the current board manifest and checker; operator msgIds 1587599529585410141, 1587599570295324815 and 1587599944968314891. Cope classes checked: budget overage, wrong terminal class, missing review verdict, branch and pull-request provenance, and unsourced status.
