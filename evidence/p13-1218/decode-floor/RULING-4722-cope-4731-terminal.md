# RULING-4722 — cope run 4731 terminal

VERDICT: VOID WITH RE-RUN for the run 4731 terminal; FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The card's WEAK findings are preserved; they are not a clean cope pass or a merge approval.

## Four-fetch

- Actual diff and refs: aa83303e8305dd29a993b86bb54a3ba278f703d6 is a direct child of 5eafc77053cdc737348f574356d6ad46e15dd1eb and adds only evidence/p13-1218/decode-floor/COPE-RUN-4727-20261228-CARD.md. Hosted GitHub and the bare mirror currently resolve to 971257ec79f6f646e94c2290a5fe0dd83d8c6baf, which contains that card as an ancestor; the hosted and mirror card SHA-256 values are both 10bc5e3272bd57cd5a23ec0a65cc66a8ab1f5fcc1358d0511a8849b3d22cb17c.
- Tip files and integrity: the card is present at the current tip, the card diff check and repository line-wrap detector pass, and the verification worktree has zero porcelain entries. A fresh archive of the PR bank at 1aea7c32 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass.
- Checks: record head aa83303e has zero check runs and combined status pending with zero statuses; PR head 1aea7c32 has five successful and four skipped check runs, zero in progress, combined status pending with zero statuses, zero formal reviews, and one open pull request; no separate link check was returned.
- Numbers against the banked baseline: independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json; the record-board manifest gives 0 of 10 decode rows at or above 80%, and that manifest is not a PR-tip artifact.

## Adjudication

- Terminal defect: the run 4731 API and terminal record leave push_verified, pushed_head, and artifacts null, while the output log also carries unhandled interactive-mode and stale-context handoff errors. The live gatekeeper register C4 states, "any terminal carrying an execution defect (failed kill, double-run, wrong config, contaminated window, \"complication\" disclosure) is VOID with a re-run; \"recorded with caveats\" does not exist." C10 permits this register as provenance. The completed state and the summary's push claim therefore do not close the terminal.
- Findings retained: A5 remains CANNOT TELL because no piboy review record for run 4727's metadata was read and the exact test command was not independently rerun. RULING-4720's no-new-void wording does not close issue #1298 or its pr_url_gap. Run 4729 is separately ruled VOID WITH RE-RUN by RULING-4721; this card's WEAK text does not close RULING-4719.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Piboy must repair run 4731's terminal record and review the run 4727 metadata anomaly; Jimmy owns the code fix; a fresh peer review is required after the run 4723 record repair.
- A same-turn cope audit for this ruling is dispatched separately; run 4734 is a distinct audit and is not a substitute for this re-run.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited card commit and the new ruling before commit; post-push readbacks are required.
- Identifier scan: the new ruling directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for the new ruling; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
