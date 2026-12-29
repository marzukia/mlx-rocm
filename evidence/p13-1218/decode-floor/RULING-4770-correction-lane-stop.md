# RULING-4770 — correction lane stop and API discrepancy addendum

VERDICT: RULING-4768 AND RULING-4769 STAND. The #1364 correction lane remains stopped pending the operator deviation decision. No duplicate dispatch, review, or merge was started.

## Evidence read this turn

- The orchestrator’s acknowledgement 2LFx79w_uoin states that RULING-4768 and RULING-4769 are already recorded on #396 and #1364, the #1364 lane remains stopped pending operator decision, and no duplicate dispatch, review, or merge occurred.
- Hall-monitor issue #1364 comments confirm run 4884 callback accounting: input+output=1278001 tokens against token_budget=1200000, 36 turns over 191 seconds, summary=null, gate_results=null, artifacts=null, salvage_head=null, pr_url=null. The preserved local live record has wall=180 seconds, an 11-second discrepancy. Salvage ref fleetwork-salvage/4884=bbb968a42d88e74b5f84b37dd6af83b35c4816dc is preserved; no branch or pull request was created.
- The same comments confirm run 4885 callback accounting: input+output=2098044 tokens against token_budget=1800000, 55 turns over 225 seconds, summary is intermediate, gate_results=null. The preserved local live record has wall=220 seconds, a five-second discrepancy. Artifacts contains branch:fix/1364-terminal-fidelity-budget; salvage ref fleetwork-salvage/4885=df20955e33ec379007ea087a227aaadb6cd82de0 is preserved. The branch exists at main 5ab0de09ec24e64d0ed0d5027cea540bd05d5bef on hosted and the bare mirror, but no pull request was opened and the worktree is clean detached at main.
- Issue #1365 separately covers run 4876 terminal_pending. It is not merged into the #1364 correction lane or used as evidence of a delivered correction.

## Ruling

- RULING-4768 and RULING-4769 remain VOID WITH RERUN / ESCALATED. The #1364 correction lane remains stopped pending the operator deviation decision. Preserve every original row and salvage ref; no silent retry, direct database edit, merge, deploy, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.
- If the operator authorizes the deviation, the next increment must be narrow, from verified main 5ab0de09, with a 1800000-token bound, deterministic repo/scope validation, one explicit token-accounting basis, and hermetic regressions for runs 4877 and 4884. Callback/local reconciliation and the broader terminal-fidelity work remain deferred. The branch must be pushed, a pull request opened citing #1364, and the PR URL recorded before exit. Fresh cross-agent xhigh review precedes any peer merge; no self-review or merge is authorized.
- The API and local wall-time discrepancies are preserved for the orchestrator’s terminal-record fidelity review; neither figure is silently normalized.

## Provenance

- Sources read: orchestrator acknowledgement 2LFx79w_uoin; hall-monitor issue #1364 comments and issue #1365 reference; RULING-4768 and RULING-4769; preserved local live and handoff records; GitHub pull/check APIs; GATEKEEPER CODE C2, C4, C6, C7, C15, and C20.
