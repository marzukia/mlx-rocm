# RULING-4730 — run 4750 correction audit terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD for pull request #23; RUN 4750 TERMINAL: COMPLETED WITH FINDINGS, NOT A CLEAN COPE PASS. The correction card's BROKEN disposition of RULING-4729 is accepted.

## Four-fetch performed for this ruling

- Run record: state=completed, terminal=true, head=b6d844060adcc1e9dac75753e0a1d9fa08d19b1b, pushed=true, push_verified=true, gate_results populated, a complete final summary and output log, and dirty_at_end=false. Metadata findings remain visible: pr_url_gap records a record-branch open-pull-request API 404, pushed_head=null, artifacts contain only the branch, and the output carries stale-context diagnostics. These are control-plane findings, not a newly invented automatic VOID class.
- Actual diff and refs: commit 2b67286e adds the correction card and b6d84406 corrects its API-view disclosure. Hosted GitHub and the bare mirror both resolve to b6d84406; the card MD5 is 35ab0976ad19f55402dfe6faaf837b70 on both, and the interval diff check returns 0.
- Files at the branch tip: a fresh archive of the exact pull-request bank contains 183 files; MD5SUMS has 182 entries and 182 of 182 checks pass. The hosted and mirror card blobs match.
- Checks: the exact pull-request head returns nine check runs, five successful and four skipped, zero in progress, combined status pending with zero statuses, four check suites including three queued app suites and one successful Actions suite, one completed successful Build and Test Actions workflow, zero formal reviews, one open pull request, and no link-named check run. The record head returns zero check runs, pending status with zero statuses, three queued app suites, and zero Actions runs. Unauthenticated pull-request API reads return clean while authenticated reads return blocked at the same head; neither view is presented as an unqualified current state.
- Numbers against the banked baseline: independent recomputation reads 70 five-pair records and 42 three-pair records, with zero invalid records and zero analysis mismatches in each population. Both give 2 of 7 faces at or above 80% and 7 of 7 logits_match values false; the record board gives 0 of 10 rows at or above 80%. The three-pair rounded values match six of seven public-comment values after rounding, with the nemotron exception, supporting a denominator finding rather than a stale-measurement finding. Run 4749's current record still says failed prepare with a 377-second fsck timeout and no output, worktree, head, artifacts, or gates.

## Ruling

- The correction card properly identifies the mixed three-pair mean diagnostic and five-pair median graded population, and it discloses the credential-dependent pull-request views. Its BROKEN disposition of RULING-4729 is therefore accepted; the underlying HOLD remains independently supported by the unmet trigger, exactness failures, record board, zero formal reviews, and pending status.
- Run 4750 is completed with findings, not a clean cope pass. The metadata findings are preserved for Piboy's record review; no history rewrite, silent correction, or new gate is made.
- Pull request #23 remains held. Jimmy owns the code fix. Piboy owns record repair, and any further audit must go through the fleet control plane. No merge, gate, anchor, answer-key, board-row, deploy, database edit, history rewrite, or vLLM change is ordered.

## Checks

- Format: git diff --check returned 0 for the new files; the audited card and pull-request diffs also passed.
- Identifier scan: the new-file diff count is 0; the bounded tree scan count is 27 across the six operator families, with family counts 1, 3, 15, 2, 6, and 0 in that order. The deliberate bad case fired; pre-existing tree hits remain branch items.
- Line wrap: the repository detector returned 0 for the new files and 1 for the deliberate bad case.
- Worktree cleanliness: the verification worktree has two expected new files before commit; zero porcelain entries are required after the commit and both remote readbacks.
