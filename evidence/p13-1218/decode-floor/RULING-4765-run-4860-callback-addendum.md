# RULING-4765 — run 4860 callback discrepancy addendum

VERDICT: RULING-4764 STANDS AS VOID WITH RERUN / ESCALATED. The callback record supersedes only the token-accounting basis; it does not create a verdict, card, gate result, or artifact. The correction hold remains active.

## Evidence read this turn

- Callback API record JZOqbfe5fNP1: state=unclean, terminal=true, kill_reason=budget-tokens, token_budget=150000, started_at=2026-12-29T09:09:12.651Z, finished_at=2026-12-29T09:11:50.238Z, wall_time=148 seconds. Input 314081 + output 5122 + cache_read 0 = 319203 tokens; reasoning 0; overage 169203 tokens = 112.802% of the bound. The summary is intermediate progress text; gate_results, artifacts, files_changed, and pr_url are null; pushed=false; head=3e3707d0532e90764f086035a2c26dbac4c2bf69, unchanged.
- Preserved local record used by RULING-4764: input 237006 + output 4107 + cache_read 0 = 241113 tokens, wall=100 seconds; overage 91113 tokens = 60.742% of the bound. The difference between the callback and local totals is 78090 tokens. Both records agree on the budget kill, empty final, and absence of a delivered audit card; neither supplies a countable gap-analysis verdict.
- The doer status report 7a1c34b3ea666966c0307a79 and callback record were fetched this turn. The direct credential-visible run API still returns ticket_not_visible_to_credential. No run row was rewritten.
- Identifier scan (single git grep tree pass plus path and staged-diff scans; tree/diff lines): hostname 0/0; tailnet 3/0; operator 13/0; operator-home 10/0; guest-user 0/0; guest-LAN 0/0; guest-models 0/0; personal-domain 6/0; personal-email 0/0; persona families aggregate 3043/0. Tree total 3075; staged diff 0.

## Ruling

- The callback figure 319203 is the final callback accounting basis for this addendum. The earlier 241113 figure remains labelled as the preserved local-snapshot basis, not silently replaced.
- RULING-4764 remains VOID WITH RERUN / ESCALATED. Salvage ref fleetwork-salvage/4860=742408a5adc3304d4a74143864a469de00a29c53 remains preserved. No new self-dispatch, merge, deploy, database edit, remote history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.
- The orchestrator must reconcile callback API versus preserved local accounting and deterministic terminal-record fidelity before any rerun.

## Provenance

- Sources read: callback API record JZOqbfe5fNP1; doer status report 7a1c34b3ea666966c0307a79; RULING-4764; preserved local live and handoff records; GATEKEEPER CODE C2, C4, C6, C15, and C20.
