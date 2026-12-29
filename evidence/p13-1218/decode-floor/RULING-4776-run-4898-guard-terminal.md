# RULING-4776 — run 4898 deterministic-guard terminal

VERDICT: VOID WITH RERUN / ESCALATED. The deterministic guard supplied no delivered branch diff, pull request, gate result or countable final verdict. The hall-monitor correction lane remains blocked; no mlx-rocm product change is authorized.

## Evidence read this turn

- Local terminal record: terminal=delivered, handoff trigger=empty-final, salvage manifest rc=143. The run started at 2026-12-29T15:47:06.794Z and its terminal record was written at 15:48:32Z, approximately 1.42 minutes. The local live record has verdict=null and no final output. Issue comment 8192671823 records the API row as state=unclean, terminal=true, kill_reason=budget-tokens, wall_time=90 seconds and summary=null.
- Usage arithmetic: input 632405 + output 6138 + cache_read 0 = 638543 tokens against a 600000 bound, an overage of 38543 tokens = 6.4238%. Reasoning is separately zero in the local record.
- Actual commits and files: hosted GitHub and the bare hall-monitor mirror both resolve fix/1379-terminal-fidelity-guard to base d3124157526b94202b0f25f9956fbe6ebb012fc9. The worktree diff against that base is empty and the worktree is clean. No matching open pull request exists. Salvage ref fleetwork-salvage/4898=dec01e10448af033d89b262327b40533d9ae6008 is preserved.
- Checks and delivery: there is no matching pull request and therefore no pull-request CI status to count. The local record has no gate result or pr_url. The original brief required a narrow parser/piping guard, focused tests, a branch push, a pull request and a recorded URL; none was delivered.
- Numbers against the banked baseline: the token bound is the only applicable baseline for this terminal. The overage is 38543 tokens, or 6.4238% of the bound. No mlx-rocm performance row was changed by this terminal.
- Identifier scan: tree/diff lines — hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3044/0. Tree total 3076; staged-diff total 0. Pre-existing tree hits remain a branch content-scrub item.

## Ruling

Run 4898 is VOID WITH RERUN / ESCALATED. Preserve the run row and salvage ref fleetwork-salvage/4898=dec01e10448af033d89b262327b40533d9ae6008; do not silently retry or rewrite the row. Hold hm-1379-hold-4898 remains active. The orchestrator must reconcile the terminal-fidelity control plane before another launch. The next guard attempt needs a narrower source set and an explicit token-accounting basis, with the branch, pull request, gates and pr_url delivered before exit.

No duplicate launch, self-review, merge, deploy, direct database edit, remote-history rewrite, anchor, gate, answer-key or vLLM change is authorized by this ruling.

## Provenance

Sources read: the local live, handoff, salvage and session records; the original guard brief; hosted and mirror refs; the matching-pull-request query; issue #1379 and the orchestrator's readback card. Cope classes checked: execution defect, empty final, budget overage, missing artifact, unsourced status and worktree/branch provenance.
