# RULING-4729 — run 4747 audit card and run 4749 prepare terminal

VERDICT: BROKEN for the run 4747 audit card; RUN 4749: FAILED PREPARE / NO EXECUTION; pull request #23 remains FAIL / HOLD.

## Evidence and four-fetch

- Card commit ec570e64046a09b671a78598291bd60f028b6717 is a direct child of 3e72f0d5de865e4ce73f2192180c7de566fb6b23 and adds only evidence/p13-1218/decode-floor/COPE-DECODE-UPLIFT-TERMINAL-20261228-CARD.md. Hosted GitHub and the bare mirror both resolve to ec570e64 at this read; the card MD5 is 01973c6f05688f06c1fd7bd682b56e75 on both, and the commit diff check returns 0.
- The card's F2 denominator finding is contradicted by a fresh archive of the exact pull-request bank. The battery subtree has 56 probe files and the battery-final subtree has 35 probe files. The selected current/final population is 70 records, seven faces times two arms times five processes; all 70 are present and valid, with zero analysis mismatches. Every final arm has 5 of 5 raw files, not 3 of 5. The card's claim that the raw bank supports only 56 of 70 omits the 35 final-arm files and is therefore false as a whole-bank denominator.
- The other findings do not clear the hold. F1's public-comment percentages differ from the bank, but the 2 of 7 floor result is unchanged. F3 is stale at this adjudication read: the current pull-request API says BLOCKED, not clean. F4 is supported by hall-monitor issue #1307, which records wrap_held=true for 330 changed files over the 200 cap, while the run 4742 output log does contain a final summary; the specific handoff detail is corrected without clearing the terminal. F5's target-label ambiguity is real but is not load-bearing.
- Four-fetch: the pull-request base-to-head diff has 280 changed files and git diff --check returns 0. A fresh archive contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass. The exact head returns nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, four check suites including three queued app suites and one successful Actions suite, one completed successful Build and Test Actions workflow, zero formal reviews, one open pull request, and no link-named check run. Independent recomputation reads 70 records with zero invalid records and zero analysis mismatches, gives 2 of 7 faces at or above 80%, 7 of 7 logits_match values false, and gives 0 of 10 record-board rows at or above 80%.
- Run 4749's record read at 2026-12-28T10:19Z says state=failed, terminal=true, kill_reason=prepare_failed, and summary/parse_error="bare fetch failed (fsck timed out (377s))". It has no output file, worktree, head, artifacts, or gate results. Its base was 3e72f0d5, while the live record has moved to ec570e64; any continuation must resolve the live tip again. No audit executed.

## Ruling

- F2 is a load-bearing denominator error, so the run 4747 card is BROKEN rather than a clean WEAK audit. The card and its evidence remain preserved; this ruling does not rewrite history or promote the pull request.
- The HOLD independently stands on the unmet decode trigger, the exactness failures, the record board, zero formal reviews, and the current blocked merge state. No new gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.
- Run 4749 is a prepare failure with no executed result. The affected work is stopped pending Piboy's mirror repair; no silent retry or alternate path is used.
- Required next work: Piboy must repair the mirror and route a fresh independent peer audit through the fleet control plane. Jimmy owns the code fix. The next dispatch must resolve the live hosted and mirror tips and use that tip as its base.

## Checks

- Format: git diff --check returned 0 for the new files; the audited card and pull-request diffs also passed.
- Identifier scan: the new-file diff count is 0; the bounded tree scan count is 27 across the six operator families, with family counts 1, 3, 15, 2, 6, and 0 in that order. The deliberate bad case fired; pre-existing tree hits remain branch items.
- Line wrap: the repository detector returned 0 for the new files and 1 for the deliberate bad case.
- Worktree cleanliness: the verification worktree has two expected new files before commit; zero porcelain entries are required after the commit and both remote readbacks.
