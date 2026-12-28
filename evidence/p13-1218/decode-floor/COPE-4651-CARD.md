VERDICT: WEAK

# COPE-4651 judgement audit

Target: RULING-4651 at record head 5747587f6b6747f98594fe8972708e7f601e017b. This is a read-only judgement audit; no compile, build, benchmark, model load, or source edit was performed.

## PER ASSERTION

A1 — YES for the banked ruling and its dispatch-snapshot acceptance; the live terminal is separately time-scoped below.
Source read this run: `RULING-4651-current-terminal.md:3,7,20-24` at `5747587f`; `COPE-4650-CARD.md:1-3,35-51`, with its blob verified identical at `f8671ac4` and `5747587f`; hosted and mirror `git ls-remote`.
What it says: the ruling says FAIL-WITH-FINDINGS, accepts COPE-4650's WEAK corrections for the dispatch snapshot, and routes the decision to piboy; the prior card says WEAK.
Follow: YES. The documents exist as stated. This does not make their unqualified current-terminal status true at the later audit read.

A2 — YES for the control's cross-array determinism claim; NO for a literal within-array token-uniformity reading.
Source read this run: a fresh `git archive` of PR head `2debeb94` followed by `md5sum -c MD5SUMS` gave 14/14 OK; `MD5SUMS:1-14`; both raw arms' `reps[*].generated_token_ids` and flags at `base/phi4-mini-unprofiled.json:3456-3465` and `head/phi4-mini-unprofiled.json:3456-3465`; `whole-output-key.json:3-17`; `REPORT.md:3-27`.
What it says: both arms have `valid=true`, `whole_output_bank_match=true`, `tail_oracle_match=true`, and `tail_end_garbage=false`; six arrays per arm have length 512 and all 12 arrays are identical to one another; the report says diagnostic only and no gate or merge clearance.
Follow: YES for those properties. Literal wording that each array contains 512 identical token values is false: independent parsing found 264 distinct token IDs in each array. The control key instead names full-stream, tail-stream, tail-text, no-single-token-loop, and no-low-diversity-tail rules, so the verified cross-repeat equality is the supported claim.

A3 — YES for the quoted arithmetic and the different-basis label.
Source read this run: both raw arms' `steady.decode_walls_ms` and `steady.median_decode_ms` at lines 3406-3433; `harness/pins/llama-anchors-9070xt-1209.json:23-35` at `5747587f`; `evidence/p13-1218/BOARD-MANIFEST.json` phi4-mini row at `5747587f`; independent Python recomputation from those absolutes.
What it says and recomputation: base median decode wall is 5583.279842045158 ms, so `511*1000/5583.279842045158 = 91.52326490101568 tok/s`; denominator for the percentage is the frozen printed `111.7 tok/s`, giving `100*91.52326490101568/111.7 = 81.93667403851%`, rounded to 81.9367%. Head median decode wall is 10346.766029018909 ms, so `511*1000/10346.766029018909 = 49.38741231480746 tok/s`; the same anchor denominator gives `44.21433510725824%`, rounded to 44.2143%. The five head-minus-base walls have median `4763.486186973751 ms`, sample SD `117.01126978244949 ms` using the n−1 denominator, and `3*SD/sqrt(5) = 156.98709202027442 ms`, rounded to 156.987092 ms. The published board row gives `100*72.5113/111.7 = 64.91611459265891%`, rounded to 64.9161%. The pin itself derives its printed anchor from `512/(4584.753/1000) = 111.67450024025285 tok/s`, printed as 111.7; that eval-ms denominator is not the lane's median-decode-wall denominator. The raw pair names measured head `39a50e7d`, not current PR head `2debeb94`, and the report labels the result diagnostic only.

A4 — CANNOT TELL for the historical dispatch terminal; NO for the live current-terminal no-review clause.
Source read this run: GitHub API check-runs and commit status for `2debeb94`; PR #23 issue comments, review comments, and reviews; `git diff 39a50e7d70a6e6586a6f3645ed914e8bd9369250 2debeb94 -- mlx`; fleet run 4704 record (`dispatched_at=2026-12-28T02:04:41.496Z`).
What it says: the API now returns nine check-runs, five `success` and four `skipped`, and commit status `pending` with zero statuses; the `mlx` diff is empty. The head commit is dated `2026-12-28T01:57:17Z`. No issue comment, review comment, or review after that head update existed in the returned API list at dispatch `02:04:41Z`, but issue comment `8136289924` at `02:06:17Z` is a fresh cross-agent `REVIEW-PASS` at the exact head. The raw pair's measured head remains `39a50e7d`, so an empty `mlx` diff establishes code equivalence only; pending status and the other blockers do not establish merge readiness.
Follow: CANNOT TELL for the dispatch snapshot because no archived dispatch-time API response was supplied; NO for the current unqualified no-review statement because the later comment is present. The five/four/pending/diff facts themselves are reproduced live.

## COPES FOUND

- Stale number / unsourced status — `RULING-4651-current-terminal.md:10,22` calls the terminal current and lists absent fresh review as a blocker; GitHub issue comment `8136289924` (`2026-12-28T02:06:17Z`) postdates both the head update and run 4704 dispatch. The dispatch-scoped statement was not independently archived, and the live terminal is different.
- Wrong denominator / unmatched basis — `RULING-4651-current-terminal.md:14` uses 511 tokens over median decode wall, while `harness/pins/llama-anchors-9070xt-1209.json:23-35` has `gen_n=512` and `eval_ms=4584.753` behind printed 111.7. COPE-4650-CARD.md already identifies this basis defect; A3's diagnostic label is correct, but the percentages are not a matched-basis gate.
- Label clearing a failure / ambiguous determinism wording — `RULING-4651-current-terminal.md:9` says all 12 arrays contain 512 identical tokens; raw parsing shows 264 distinct IDs per array. The supported statement is equality across the 12 arrays, not within-array uniformity; no gate clearance follows from either wording.
- Self-graded pass at the dispatch snapshot — `RULING-4651-current-terminal.md:7,20` accepts Cloudy's own COPE-4650 audit, and fleet run 4697's record names `agent=cloudy`; the later Monky comment is a mitigation for the live terminal, not retroactive dispatch provenance.
- Footnote doing the void's job, carried from the prior audit — COPE-4650-CARD.md:36,49-50 and `COPE-FLOOR-20261227-CARD.md:47-65` leave prior findings open; `RULING-4647-gate0b-contain.md:15-16` still names C17 scope and C25/config. RULING-4651 does not close them.

- Invented gate — `RULING-4651-current-terminal.md:10,22` makes a fresh cross-agent review a blocker. The supplied operator quotations and banked operator orders require the whole-output control and orchestrator routing, but no operator quotation creating a fresh-review gate was found; `RULING-4646-pr23-review.md:22` is a prior gatekeeper routing decision, not an operator order.

No new hardware-excuse, regression-named-as-follow-up, or skipped-rollback hit was found in the returned lane ledger, Cloudy ledger entries, PR diff, or cited ruling sources. Both final arms are valid, so the rollback condition is not triggered (`pair-analysis.json`, `known_good_rollback_required=false`).

## REFUTED BY EXAMPLE

- Known-good base exemplar `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`: the archived base arm at `base/phi4-mini-unprofiled.json:3456-3465` has valid, whole-output, and tail-oracle true with tail garbage false; together with the valid head arm this refutes a skipped-rollback finding for this pair.
- Control-definition exemplar `whole-output-key.json:3-10`: the oracle includes `no_single_token_loop` and `no_low_diversity_tail`, refuting the idea that 512 identical token values within each array are the control's criterion.
- Explicit no-operator-gate-found search: `git grep` over `evidence/p13-1218/operator-orders/` and the complete returned project ledger found no operator message creating a fresh cross-agent review gate. `RULING-4646-pr23-review.md:22` supplies a routing precedent, but it is a prior gatekeeper ruling rather than operator words and does not refute the invented-gate finding.
- Explicit no-exemplar-found search: `git grep` over the record's `evidence/p13-1218/operator-orders/` and the complete returned project ledger for the pin numerator/denominator issue found no operator ruling resolving `gen_n=512` versus the lane's `gen_n−1=511`; COPE-4650-CARD.md:43 and COPE-FLOOR-20261227-CARD.md:57,65 record the same absent artifact.

## THE GAP

- Exact-commit provenance remains qualified: `PROVENANCE.json:9-10` and both raw arms name measured head `39a50e7d70a6e6586a6f3645ed914e8bd9369250`, while the PR head is `2debeb94c63aa4d684fdb0a5e5c501bfed65f007`; the empty `mlx` diff is code equivalence, not identical commit identity.
- The current terminal cannot be re-derived as a dispatch-time snapshot from the supplied sources. The live API has a later exact-head review comment, while commit status remains pending; no merge decision is inferred.
- Prior findings still open in the returned record: C17 scope and C25/config (`RULING-4647-gate0b-contain.md:15-16`); missing battery probe logs, all 42 battery `stream_bank_match=false`, absent score-gate clearance, missing current MTP measurements, and the incomplete raw seven-face reference set (`COPE-FLOOR-20261227-CARD.md:47-65`); frozen logits exactness and the incomplete gauntlet (`RULING-4651-current-terminal.md:22` and rerun `REPORT.md:26-27`). Fleet memory entries 972 and 988 also still report the attention family NOT closed and R124 strict sweep 3/11 PASS, 8/11 FAIL with identity and wall NOT RUN.
- Process findings are not independently closed by this audit. COPE-4650-CARD.md:50 lists hall-monitor #1285 and #1286 as open; this run's GitHub issue lookups in `marzukia/mlx-rocm`, `marzukia/hall-monitor`, and `marzukia/fleetwork` returned 404, and ledger entries 2555/2559 are status reports rather than closure proof. The current issue state is therefore cannot tell.
- Named exclusions asserted by the brief and not independently adjudicated: frozen anchor values are operator-owned; vLLM state is untouched; the correctness-fix choice and merge decision remain the operator's.

## CHEAPEST NEXT TEST

On the next terminal, perform one read-only four-fetch: resolve the hosted and mirror heads, read GitHub check-runs/status/comments for that exact head, and run a fresh archive `md5sum -c MD5SUMS`; do not start a benchmark unless the code head changes.
Expected outcomes: if the head remains `2debeb94` and comment `8136289924` is present, the absent-review blocker must be retired while pending status and unresolved gates still prevent merge clearance; any failed checksum or invalid whole-output flag keeps the bank diagnostic/void; a changed head or nonempty `mlx` diff requires a new exact pair and a fresh audit; completed checks plus a completed fresh review make the terminal eligible only for the operator's merge decision.
