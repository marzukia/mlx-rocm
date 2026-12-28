# RULING-4728 — run 4748 unclean terminal

VERDICT: VOID WITH RE-RUN for run 4748 terminal; pull request #23 remains FAIL / HOLD. Janky run 4747 remains the separate RULING-4727 independent peer audit and is not adjudicated here.

## Evidence and four-fetch

- Run record read at 2026-12-28T10:11Z: state=unclean, terminal=true, kill_reason=mem-soft, summary=null, gate_results=null, mem_peak=15,662,501,888 bytes against the 16G cap, pushed=false, files_changed=null, and head=base_commit=e3f700410df0878997277eb76c13661e1ec7f0cd. The output log has no verdict or gate lines. The API salvage_head field is null, but the direct ref read preserves refs/heads/fleetwork-salvage/4748 at 4b9f919de7fc0f5470522a9be7f8005d91664a2e; the null field does not erase that ref.
- Piboy say pWGBiNTtC4Vy confirms the recurrence, preserves the salvage, routes any continuation through the fleet control plane, and names Janky run 4747 as the independent peer-audit owner. It is a process record, not an operator gate.
- Provenance: the live register at lines 170 and 182 supplies C4 and C10, and the operator order at evidence/p13-1218/operator-orders/2026-12-28-decode-uplift-exactness.md supplies message ids 1586963847535919207 and 1586964027999780896. RULING-4725's retraction of earlier C4-based labels is not reopened or rewritten here.
- Four-fetch: the record commit e3f70041 adds only the RULING-4727 ruling and its brief; run 4748 added no commit or pushed head. The pull-request base-to-head diff has 280 changed files and git diff --check returns 0. A fresh archive of the pull-request bank contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass. The exact pull-request head returns nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, four check suites including three queued app suites and one successful Actions suite, one completed successful Build and Test Actions workflow, zero formal reviews, one open pull request, and no link-named check run.
- Numbers against the banked baseline: independent recomputation reads 70 arm-process records with zero invalid records and zero analysis mismatches. Final decode results give 2 of 7 faces at or above 80%, 7 of 7 logits_match values false, and the record board gives 0 of 10 rows at or above 80%. These are banked context, not a new run 4748 measurement or a record-branch performance pass.

## Ruling

- The direct memory stop and missing verdict and gate evidence make this terminal unclean. VOID WITH RE-RUN is the terminal disposition under the live register; this ruling does not create a new gate or reverse the earlier retraction.
- Preserve refs/heads/fleetwork-salvage/4748. Any continuation must go through the fleet control plane. No duplicate continuation or duplicate independent peer review is created by this ruling.
- Pull request #23 remains held. Jimmy owns the code fix. No merge, gate, anchor, answer-key, board-row, deploy, database edit, history rewrite, or vLLM change is ordered.

## Checks

- Format: git diff --check returned 0 for the new files; the audited pull-request diff also passed.
- Identifier scan: the new-file diff count is 0; the bounded tree scan count is 27 across the six operator families, with family counts 1, 3, 15, 2, 6, and 0 in that order. The deliberate bad case fired; pre-existing tree hits remain branch items.
- Line wrap: the repository detector returned 0 for the new files and 1 for the deliberate bad case.
- Worktree cleanliness: the verification worktree has two expected new files before commit; zero porcelain entries are required after the commit and both remote readbacks.
