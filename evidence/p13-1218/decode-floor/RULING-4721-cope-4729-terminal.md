# RULING-4721 — cope run 4729 terminal

VERDICT: VOID WITH RE-RUN for the run 4729 terminal; FAIL-WITH-FINDINGS / HOLD for pull request #23 at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The card's WEAK findings and the underlying bank are preserved; they are not a clean cope pass or a merge approval.

## Four-fetch

- Actual diff and refs: 5eafc77053cdc737348f574356d6ad46e15dd1eb is a direct child of 697b3f72436876e91fdfd721e8c499c3f633573c and adds only evidence/p13-1218/decode-floor/COPE-PEER-4723-20261228-CARD.md; hosted GitHub and the bare mirror both resolve to 5eafc770, and the hosted and mirror card SHA-256 values are both 86cd8d2ca120db7b7c547a527393b3ec2d3fe4fa61322ca36b511951ead5291f.
- Tip files and integrity: a fresh archive of the PR bank at 1aea7c32 contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass; the card diff check and repository line-wrap detector pass in a clean extraction; the verification worktree has zero porcelain entries.
- Checks: record head 5eafc770 has zero check runs and combined status pending with zero statuses; PR head 1aea7c32 has five successful and four skipped check runs, combined status pending with zero statuses, zero formal reviews, and merge state blocked; no separate link check was returned; the open-pull-request count is one.
- Numbers against the banked baseline: independent raw recomputation over 70 arm-process records gives 2 of 7 faces at or above 80% and 7 of 7 logits_match values false, with zero median or percentage mismatches against analysis-v5.json; the record-board manifest gives 0 of 10 decode rows at or above 80%, and that manifest is not a PR-tip artifact.

## Adjudication

- C4 source: the live gatekeeper register C4 states, "any terminal carrying an execution defect (failed kill, double-run, wrong config, contaminated window, \"complication\" disclosure) is VOID with a re-run; \"recorded with caveats\" does not exist." C10 expressly permits the operator's channel line or this register as provenance. The run 4729 output log also carries unhandled interactive-mode and stale-context handoff errors, so its completed state is not accepted as a clean terminal. The audit's A2 CANNOT TELL is not accepted as a refutation of the void; the separate banked operator artifact remains scope and cope-order evidence, not a new gate.
- Findings retained: the missing ROCm runtime is an additional targeted-test blocker; the narrow PR-head ruff results remain findings; the stale active-status wording is corrected by this read; the record-board versus PR-tip provenance caveat remains.
- Scope: no gate, anchor, answer-key, board-row, merge, deploy, database edit, history rewrite, or vLLM change is ordered.

## Required next work

- Piboy must repair run 4723's terminal record and correct the skipped-check count; Jimmy owns the code fix; a fresh peer review is required after that record repair.
- A same-turn cope audit for this ruling is dispatched separately; run 4731 is a distinct audit and is not a substitute for this re-run.
- Pull request #23 remains held.

## Checks

- Format: git diff --check passed for the audited card commit and the new ruling before commit; post-push readbacks are required.
- Identifier scan: the new ruling directory scan returned 0 occurrences and PASS; a deliberate bad case fired with exit 1; pre-existing tree hits remain branch items.
- Line wrap: the repository detector passed for the new ruling and the audited card; a deliberate bad case fired with exit 1.
- Worktree cleanliness: the verification extraction was clean before commit; hosted and mirror readbacks are required after push.
