# RULING-4724 — cope run 4735 terminal

VERDICT: VOID WITH RE-RUN for the run 4735 terminal; FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The audit's WEAK label is preserved, with its C22 and CI-inventory findings accepted. This is not a clean cope pass or a merge approval.

## Four-fetch

- Actual diff and refs: 05f999a7dfd7e880670f4c5ba3b7809304727e51 is a direct child of 862d1b533d8d8aa1bfa58450fdc7b428ae0654e4 and modifies only evidence/p13-1218/decode-floor/COPE-RUN-4731-20261228-CARD.md. Hosted GitHub and the bare mirror both resolve to 05f999a7, and the hosted and mirror card SHA-256 values are both a74e71d36348b2a0e871703d6b847a700d7c4067855d09ffb50625200ee859b2.
- Tip files and integrity: a fresh archive of the PR bank at 1aea7c32 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass; the card diff check and repository line-wrap detector pass; the verification worktree has zero porcelain entries.
- Checks: record head 05f999a7 has zero check runs, combined status pending with zero statuses, and three queued app check-suites; PR head 1aea7c32 has five successful and four skipped check runs, zero in progress, combined status pending with zero statuses, a completed successful Build and Test Actions workflow, three queued app check-suites plus that Actions suite, zero formal reviews, merge state blocked, and one open pull request; no link-named check was returned.
- Numbers against the banked baseline: independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json; the record-board manifest gives 0 of 10 decode rows at or above 80%. C22 containment fails: the PR head is not an ancestor of the record head, GitHub compare returns diverged for the PR bank and both measurement heads, and BOARD-MANIFEST.json is absent at the PR tip. The raw bank is therefore off-branch context, not a counted record-branch performance result.

## Adjudication

- C22 finding accepted: the PR-tip raw bank, the measurement heads, and the record-tip board are different provenance domains. No single-tree fresh product measurement exists. The record-board 0 of 10 result independently supports the HOLD; the off-branch 2 of 7 arithmetic is not presented as an executed record-branch pass.
- CI inventory accepted: the queued app check-suites and the completed Actions workflow are named above. No link-named check returned is an API observation, not proof that no external link check exists.
- Metadata qualification accepted: null push_verified means no claim, not proof of a failed push. Direct session evidence and the hosted and mirror readbacks prove the pushes. The terminal VOID rests on the output-log complication disclosures and missing record fields, not on a false failed-push claim.
- Register and test scope: the live register and banked extract carry the C4/C10 text; the changelog row is a different historical entry. The missing Discord message id remains disclosed. Four card-contract methods are not product tests, and full-tree ruff failures remain pre-existing branch items.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Piboy must repair run 4735's terminal record and review the metadata anomaly; Jimmy owns the code fix; a fresh peer review is required after the run 4723 record repair. A contained rerun is required before the raw bank can be used as record-branch performance evidence.
- A same-turn cope audit for this ruling is dispatched separately; run 4739 is a distinct audit and is not a substitute for this re-run.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited card commit and the new ruling before commit; post-push readbacks are required.
- Identifier scan: the new ruling directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for the new ruling; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
