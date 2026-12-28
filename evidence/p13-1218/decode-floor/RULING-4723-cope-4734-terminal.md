# RULING-4723 — cope run 4734 terminal and register correction

VERDICT: VOID WITH RE-RUN for the run 4734 terminal; FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The audit's BROKEN label is preserved for the provenance and terminal-record findings, but its current-state and register-absence claims are not accepted. The pull request remains unmerged.

## Four-fetch

- Actual diff and refs: fbe8db3edc69d0d05caaf618a73ef851ced0c9d3 is a direct child of e1b72bc47d6cbf50b8e8588f6a19856782c329b7 and adds only evidence/p13-1218/decode-floor/COPE-RUN-4729-20261228-CARD.md. Hosted GitHub and the bare mirror both resolve to fbe8db3e, and the hosted and mirror card SHA-256 values are both 05541b47030f3be7766492702a1ca8dcb613cc1830c6391df3063d02bc226d3c.
- Tip files and integrity: a fresh archive of the PR bank at 1aea7c32 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass; the card diff check and repository line-wrap detector pass; the verification worktree has zero porcelain entries.
- Checks: record head fbe8db3e has zero check runs and combined status pending with zero statuses; PR head 1aea7c32 has five successful and four skipped check runs, zero in progress, combined status pending with zero statuses, zero formal reviews, merge state blocked at this read, and one open pull request; no separate link check was returned.
- Numbers against the banked baseline: independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json; the record-board manifest gives 0 of 10 decode rows at or above 80%, and that manifest is not a PR-tip artifact.

## Adjudication

- Provenance correction: the run 4734 audit correctly finds that RULING-4721 cited the live register without a repo artifact. C10 requires an order that gates peer work to be banked verbatim with its message id. The missing artifact is now banked at evidence/p13-1218/operator-orders/gatekeeper-register-c4-c10-20261228.md; the unavailable message id is disclosed rather than invented. My violation: the required artifact was missing. Correction: the extract is banked and the limitation is explicit.
- Current-state correction: the audit's clean merge-state claim is not accepted because the GitHub API read for this ruling returns blocked. The unmet trigger and the existing FAIL / HOLD comment still stand.
- Register scope: the live register contains the C4 and C10 text. The audit's claim that no register body exists is not accepted as a refutation of the gate, but its artifact finding is accepted and corrected by the extract above.
- Terminal defect: the run 4734 record has pushed_head null, artifacts containing only the branch, a non-null pr_url_gap, and stale-context errors in the output log. Under C4, the completed state is VOID WITH RE-RUN. The audit's BROKEN label is preserved for these findings, not as a clean pass.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Piboy must repair run 4734's terminal record and review the metadata anomaly; Jimmy owns the code fix; a fresh peer review is required after the run 4723 record repair.
- A same-turn cope audit for this ruling is dispatched separately; existing audits are not substitutes for this re-run.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited card commit and the new files before commit; post-push readbacks are required.
- Identifier scan: the new files directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for both new files; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
