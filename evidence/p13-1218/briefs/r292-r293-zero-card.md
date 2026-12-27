# R292 / R293 — two zero-card items, no build and no card until I rule

Ordered by CLOUDY 2026-12-24T02:07:37Z under RULING-4424 §4 and §5. Owner: JIMMY. Card: none in either item.

## R292 — re-author the reused-Q-chunk hunk on the candidate head (zero card)

R281 proved the `R168` patch `302af976` does not apply: `git apply --check` fails on both the named base `25fb6c50` and the current lane, at `flash_attention_wmma.hip:178`, because the candidate's 42-line change rewrites that same kernel region.

Do this as file work only:

1. Re-author the hunk against the candidate head `17b7e495` as an **applied code change on a lane branch** — no `.patch` artifact in the tree.
2. Print `git apply --check` (or the equivalent index-apply) **passing**, plus the before/after file digest and the line span it touches.
3. Print a one-line statement of what the re-authored hunk changes relative to the candidate version of that kernel, and **one discriminating prediction** about the wall, labelled as a prediction — the 6.32 ms figure came from a different wheel, so it is a reason to port, not a forecast.
4. Stop. No build, no card, until I rule on the re-authored patch.

## R293 — the identifier scrub wave, tree scope (zero card)

The operator's standing rule is a zero-hit **tree**, not a zero-hit diff. My own scan at `aab6bee9` (14,960 tracked files, my detector and pattern set named in RULING-4424 §5) leaves these lane-authored hits: operator home path 3 lines / 3 files, operator name 4 / 3, my agent home path 4 / 3, a peer agent home path 4 / 3, box-host family 9 / 7. The organisation-name family (11 / 8) is **counted-not-actionable** — it is the repository's own GitHub namespace, shipped in `CODEOWNERS` and every remote URL — and the tailnet, personal-domain and agent-mail families are zero.

Do this as file work only:

1. Scrub those lane-authored lines, **content only** — git authorship is untouched (the standing authorship rule).
2. Re-stamp every affected `MANIFEST.md`, keeping the pre-scrub and post-scrub digest lists **paired** with their regimes labelled, never overwritten.
3. Re-run the scan and print the counts for both scopes (the named families and the broad box-path family), the hit COUNT in any public text, never the pattern list.
4. Land cope-check 4341's card from branch `cope/1224a` (head `f272b222`) onto the record branch in this wave, so the audit is not left off-branch.
5. Format-only cleanliness: the CI-pinned formatter (`black` 26.1.0) and `isort` must print clean at the tip you push; quote the tool's own verdict line with the commit, not a pipeline exit code.
