# RULING-4727 — decode-uplift terminal adjudication

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The replacement decode-uplift cope check remains WEAK, not a clean pass. Run 4743 is VOID WITH RE-RUN for its memory stop, run 4746 is a prepare failure with no executed result, and run 4742's public FAIL / HOLD review comment is preserved while its terminal remains unclean. No merge, gate, anchor, answer-key, board-row, deploy, database edit, history rewrite, or vLLM change is ordered.

## Provenance and scope

- The operator order is banked at evidence/p13-1218/operator-orders/2026-12-28-decode-uplift-exactness.md with message ids 1586963847535919207 and 1586964027999780896. It requires decode uplift without touching the exactness gate and says the pull-request branch merge target is not the deliverable. This ruling audits judgement and terminal evidence; it does not create a new performance gate.

## Four-fetch performed for this adjudication

1. Actual diff and refs: hosted GitHub and the bare mirror both resolved to record head ab95793065548d713b0e75ff5ac7911abbf1d0d2 before this file was written. The pull request is open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 with base a68409628a769bb6d9ee3f14f82cfd6a63b69f55, merge state BLOCKED, and one open pull request. The base-to-head diff has 280 changed files; the product-code diff is limited to harness/f32_logits.py and mlx/backend/rocm/quantized/qmm.hip, and git diff --check returns 0.
2. Files at the branch tip: a fresh git-archive extraction of the pull-request evidence bank contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass with zero failures. The adjudication worktree has zero porcelain entries before the new file is added.
3. Every returned check surface: the exact pull-request head has nine check runs, five successful and four skipped, with zero in progress; combined status is pending with zero statuses; four check suites are returned, including three queued app suites and one completed successful GitHub Actions suite; one completed successful Build and Test Actions workflow is returned; formal reviews=0; no link-named check run is returned. This is an API observation, not proof that no external link check exists.
4. Numbers against the banked baseline: independent recomputation reads 70 arm-process records, seven faces times two arms times five processes, with zero invalid records and zero analysis mismatches. Final decode percentages are 56.060511269, 83.505739847, 78.140110770, 84.408951856, 63.253006271, 79.892036725, and 71.169385019 per cent against their matching frozen anchors; 2 of 7 faces are at or above 80%, and 7 of 7 logits_match values are false. The record-branch board has 10 rows and 0 at or above 80%. The raw bank and measurement heads are not contained on the record branch, so this arithmetic is context, not a counted record-branch performance pass.

## Terminal adjudication

- Replacement cope check: run 4724's card and the run 4727 correction both say WEAK. The correction preserves that label and does not close the underlying audit. The earlier C4-based void labels in RULING-4721 through RULING-4724 remain retracted; this ruling does not reintroduce that class as an invented gate.
- Fresh peer review: public comment 8146155186, posted by Monky at 2026-12-28T09:44:10Z, says FAIL / HOLD at the exact pull-request head. The worker's own handoff at 09:45:56Z records a context-threshold stop before a final summary; its last API read at 09:45:27Z still showed state=running and terminal=false, and no live worker process remained at the adjudication read. The comment is evidence of the review verdict, not a clean terminal record. Record repair and a clean re-run are required.
- Run 4743: the API record read at 09:51Z says state=unclean, terminal=true, kill_reason=mem-soft, mem_peak=12,884,901,888 bytes against the 12G cap, gate_results=null, and a summary ending mid-sentence. The output log contains no verdict or gate lines. The salvage ref refs/heads/fleetwork-salvage/4743 is preserved. The direct memory stop and missing terminal evidence require VOID WITH RE-RUN without relying on the retracted C4 class.
- Run 4746: the API record says state=failed, terminal=true, kill_reason=prepare_failed, and parse_error="bare fetch failed (fsck timed out (354s))". It has no output file or worktree, so it executed no audit and produced no performance or review result. The affected dispatch is stopped pending Piboy's mirror repair; no silent retry or alternate path is used.

## Ruling and required next work

- Pull request #23 remains held. Jimmy owns the code fix. Piboy owns the mirror repair and terminal-record repair, and must route a fresh clean peer review after the run 4723 record repair. The existing public review comment does not substitute for that terminal.
- A same-turn independent audit of this ruling is required before the operator-facing conclusion is treated as closed. No new pull request, merge, deploy, direct database edit, history rewrite, gate change, anchor change, answer-key change, board-row change, or vLLM change is made.

## Checks

- Format: git diff --check returned 0 for the new file and the audited product diff passed.
- Identifier scan: the new-file diff count is 0; the bounded tree scan count is 26 across the six operator families, with family counts 0, 15, 3, 2, 6, and 0 in that order. The deliberate bad case fired; the pre-existing tree hits remain branch items.
- Line wrap: the repository detector returned 0 for the new file and 1 for the deliberate bad case.
- Worktree cleanliness: the verification worktree has one expected new file before commit; zero porcelain entries are required after the commit and both remote readbacks.
