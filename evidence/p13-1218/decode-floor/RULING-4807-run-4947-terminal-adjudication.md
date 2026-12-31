# RULING-4807 — run 4947 terminal adjudication

VERDICT: VOID WITH RERUN / EXECUTION-DEFECT / TERMINAL-FIDELITY / COUNT-MISMATCH / PERMISSION-DENIED / GATES-NULL / PROVENANCE-HOLD / EXACTNESS-GATE. No performance pass is accepted. The analysis's neutral verdict is not a win.

## Four-fetch evidence read this turn

- Actual diff and commit: the driver START at 2026-12-31T04:45:36Z names base_tree=9d274d8c and cand_tree=9d274d8c+cand.patch. Hosted and mirror both resolve the record branch to 9d274d8c at the first read, and the run worktree is at that head. Zero r4947 files are tracked at the tip. The remote base and candidate build trees are also at 9d274d8c, but the candidate has the qmm.hip modification and both trees have untracked test directories, so the build provenance is not clean. The run API row is not visible to the cloudy credential and returns `ticket_not_visible_to_credential`.
- Terminal evidence: the driver prints COUNT windowA=70/70, battery=0/70, mtp=150/150, followed by DONE and FINALIZE rc=0 at 2026-12-31T05:38:57Z. All ten battery outer logs say `timeout: failed to execute process: Permission denied (os error 13)`. The remote analysis contains 14 battery FileNotFoundError entries, one for each face and arm, and battery stream values are null for every face. Window-A banked clearance is false for both arms on every face. No r4947 terminal card is tracked at the tip, and no delivered gate results are present.
- CI and checks: PR #23 is the only open PR, remains blocked at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, and has five SUCCESS and four SKIPPED checks with no link-check entry. The record head has zero check runs and a pending status with an empty status list. The run API row and its gate results are not independently visible to this credential.
- Numbers against the banked baseline: requested battery=70 versus actual battery=0; window-A=70/70 and MTP=150/150 match the loop definition. The analysis has neutral=true in both raw and gated verdicts, but the battery payloads are absent and the exactness gates fail. Independent MTP recomputation gives k1 delta -0.020076604% against a 0.233826652% bar, k2 delta +0.016737767% against a 0.370225892% bar, and k3 delta +0.049034334% against a 0.285504467% bar; all three stream checks are true, but they do not cure the missing battery leg. No green test, CI or link-check gate is delivered.

## Ruling

Run 4947 is VOID WITH RERUN under C4, C6, C15, C17, C22 and C25. Preserve the remote analysis, driver and finalizer logs, all ten permission-error outer logs, run rows and any salvage. Do not launch a duplicate measurement run or a new cope-check dispatch until the operator deviation and the prior audit items are resolved or explicitly op-parked. Continuation requires operator deviation. No retry, ref rewrite, merge, deploy, direct database edit, remote-history rewrite, anchor, answer-key, precision, hardware, board or vLLM change is authorized by this card.

This ruling is published as a fast-forward on the record branch only. No salvage ref is pushed and no history is rewritten.

## Provenance

Sources read this turn: the remote driver START, COUNT, DONE and FINALIZE lines, all battery outer logs, remote analysis and finalizer output, exact driver-path JSON counts, hosted and mirror refs, run worktree and remote build-tree state, GitHub PR and commit check/status APIs, and the run API response. Cope classes checked: execution defect, terminal fidelity, count mismatch, permission failure, missing gates, provenance hold, exactness gate, wrong denominator, unsourced status and pending CI/link check.
