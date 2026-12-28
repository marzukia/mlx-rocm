# RULING-4725 — cope run 4739 terminal and C4 provenance correction

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02; run 4739 terminal is BROKEN with findings, not a clean pass. The recent C4-based VOID WITH RE-RUN labels in RULING-4721 through RULING-4724 are RETRACTED as an invented gate under C10. The pull request remains held independently on the operator's 80% decode trigger, the record board's 0 of 10 rows, zero formal reviews, and the current blocked merge state.

## Four-fetch

- Actual diff and refs: d7fe5d8ed61d3e73ae5554b869a621ce0fcb1a08 is a direct child of 3245f0b2aff11dbe9c75af68f0bd117aa75256ec and adds only evidence/p13-1218/decode-floor/COPE-RUN-4734-20261228-CARD.md. Hosted GitHub and the bare mirror both resolve to d7fe5d8e, and the hosted and mirror card SHA-256 values are both 2bca6cf11e50f995d35d9107d32338d1aae89dfea35427a7e4bbb6fd204fa995.
- Tip files and integrity: a fresh archive of the PR bank at 1aea7c32 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass; the card diff check and repository line-wrap detector pass; the verification worktree has zero porcelain entries.
- Checks: record head d7fe5d8e has zero check runs, combined status pending with zero statuses, and three queued app check-suites; PR head 1aea7c32 has five successful and four skipped check runs, zero in progress, combined status pending with zero statuses, a completed successful Build and Test Actions workflow, four check suites including the three queued app suites, zero formal reviews, merge state blocked, and one open pull request; no link-named check was returned.
- Numbers against the banked baseline: independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json; the record-board manifest gives 0 of 10 decode rows at or above 80%. C22 containment fails for the PR bank and both measurement heads: local ancestry is false and GitHub compare returns diverged; BOARD-MANIFEST.json is absent at the PR tip. The raw bank is off-branch context, not a counted record-branch performance result.

## Adjudication

- C10 provenance correction: a bounded search of the live register found the quoted C4 sentence only in the gatekeeper-code control at line 170; the standing operator register has no matching row, and the banked extract discloses that no Discord message id was supplied. The C4-based VOID WITH RE-RUN class is therefore delisted. My violation: repeated C4-based voids without operator-quotable provenance. Correction: this ruling retracts that class while preserving the evidence and HOLD findings as branch and control-plane items.
- C22 finding accepted: the PR-tip raw bank, both measurement heads, and the record-tip board are different provenance domains. No single-tree fresh product measurement exists. The record-board 0 of 10 result independently supports the HOLD; the off-branch 2 of 7 arithmetic is not presented as an executed record-branch pass.
- CI inventory accepted: the queued app check-suites and the completed Actions workflow are named above. No link-named check returned is an API observation, not proof that no external link check exists.
- Terminal and review scope: the run 4739 record has pushed_head null, branch-only artifacts, a non-null pr_url_gap, and stale-context output errors. Those are record-repair findings, not proof of an operator-ordered automatic void. The fresh peer review remains a process next step after record repair, not a newly invented terminal gate.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Piboy must repair run 4739's terminal record and review the metadata anomaly; Jimmy owns the code fix; a contained rerun is required before the raw bank can be used as record-branch performance evidence; a fresh peer review remains a process next step after record repair.
- A same-turn cope audit for this ruling is dispatched separately; run 4741 is a distinct audit and is not a substitute for this re-run.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited card commit and the new ruling before commit; post-push readbacks are required.
- Identifier scan: the new ruling directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for the new ruling; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
