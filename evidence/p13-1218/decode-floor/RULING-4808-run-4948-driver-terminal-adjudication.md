# RULING-4808 — run 4948 driver-terminal adjudication

VERDICT: FAIL-WITH-FINDINGS / HOLD. The measurement driver completed 70/70/150 and finalizer rc=0, but no performance pass or merge-ready claim is accepted. The agent process is still finalizing tests, so this ruling does not treat that process as a clean terminal.

## Four-fetch evidence read this turn

- Actual diff and commit: the driver START at 2026-12-31T06:17:23Z names base and candidate head `65de3dddb1e338422b962339cb93a275983dcd38` and the candidate qmm.hip diff. Hosted and mirror both resolve the record branch to that head at the first read, and zero r4948 files are tracked at the tip. Remote build logs name the same head and record base MD5 `309d8ffc6d037bcf92b59e024520c358` and candidate MD5 `a61e6be243c9edbdc1ad39adaa123a47`. The candidate has the intended qmm.hip modification and untracked test directories; the base also has untracked test directories. The run API row is not visible to the cloudy credential and returns `ticket_not_visible_to_credential`.
- Files and evidence: local and remote analysis have the same MD5 `00c957d1ead9b488b01a30f22604668d`. No r4948 files are tracked at the tip and no raw manifest is delivered. Independent driver-path counts are window-A=70/70, battery=70/70 and MTP=150/150, with 361 JSON files including analysis and per-face battery summaries. Per-arm terminal cards report rc=0 and instrument complete pending Cloudy percentage; they do not compute the anchor percentage themselves.
- CI and checks: PR #23 is the only open PR, remains blocked at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02`, and has five SUCCESS and four SKIPPED checks with no link-check entry. The record head has zero check runs and a pending status with an empty status list. No delivered targeted-test, CI or link-check gate results are present; Jimmy’s live output says targeted tests are still running.
- Numbers against the banked baseline: the raw verdict has one regression, nemotron-e4b battery delta 10.814733920% against a 0.333882013% bar. Independent recomputation from the analysis absolutes confirms that delta and bar: candidate minus base divided by the same base median, and untouched base spread divided by that base median. The gated verdict is neutral only because window-A exactness is false on all seven faces and battery stream matching is false for gemma-4-e4b and nemotron-e4b. MTP deltas are within their bars with stream matches true: k1 +0.024027519% against 0.382359539%, k2 +0.011959178% against 4.720312890%, and k3 +0.058981587% against 3.202732252%. Those legs do not make a full-board pass.

## Ruling

FAIL-WITH-FINDINGS / HOLD under C3, C4, C6, C15, C17 and C22. RULING-4715 establishes the same class when evidence integrity passes but exactness and merge controls fail: complete counts and matching analysis support a hold, not a performance pass. Preserve the raw payloads, analysis, driver and finalizer logs, per-arm terminal cards and all run rows. Do not merge or deploy.

Required before any performance pass: deliver the raw manifest and every required gate result, resolve the banked exactness and stream mismatches, complete the targeted tests and CI and link checks, and obtain a fresh peer review. No new cope-check dispatch is authorized under RULING-4805’s active hold; this is a deliberate hold, not a skipped control. No retry, ref rewrite, anchor, answer-key, precision, hardware, board or vLLM change is authorized by this card.

This ruling is published as a fast-forward on the record branch only. No salvage ref is pushed and no history is rewritten.

## Provenance

Sources read this turn: the remote driver START, COUNT, DONE and FINALIZE lines, remote and local analysis, per-arm terminal cards, build logs and build-tree state, independent driver-path JSON counts, hosted and mirror refs, GitHub PR and commit check/status APIs, and the run API response and local live record. Cope classes checked: execution defect, terminal fidelity, exactness gate, stream mismatch, missing gates, provenance hold, wrong denominator, unsourced status and pending CI/link check.
