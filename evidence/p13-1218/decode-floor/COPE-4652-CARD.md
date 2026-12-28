VERDICT: HELD

# COPE-4652 judgement audit

Read-only judgement audit at record head `aec688f740d2347898635ab88178c42de6fcf15a`.
No compile, build, benchmark, model load, or source edit was performed. Scratch
extractions are under `$HOME/cope-4652-scratch`.

## PER ASSERTION

A1 — YES.
Source read this run: `RULING-4652-cope4651-adjudication.md:3,7-18` at
`aec688f7`; `COPE-4651-CARD.md:1-3` at `ba88be4d`. The COPE card blob is
`90c0cf9e95270d3885862eeb962e8dd411cd11fd` at both commits.
What it says: the ruling accepts a WEAK audit and keeps PR #23 at HOLD / not
merge-ready; the prior card's first line is `VERDICT: WEAK`.
Follow: YES.

A2 — YES for the bank stored at PR head `2debeb94`; exact measurement-head
provenance remains qualified below.
Source read this run: a fresh `git archive` of `2debeb94`, then `md5sum -c
MD5SUMS` in the extracted `full-output-base-head-rerun-20261228/`; both raw
`base/` and `head/` `phi4-mini-unprofiled.json` files; `REPORT.md:3-27`.
What it says: all 14 listed MD5 checks passed. Independent JSON parsing found
six arrays per arm, each of length 512 with 264 distinct token IDs; all 12
arrays are identical. Both arms have `valid=true`,
`whole_output_bank_match=true`, `tail_oracle_match=true`, and
`tail_end_garbage=false`.
Follow: YES.

A3 — YES; the different-basis qualification is necessary and is present.
Source read this run: both raw arms' `steady.decode_walls_ms` and
`steady.median_decode_ms`; `harness/pins/llama-anchors-9070xt-1209.json` Phi-4
row at `aec688f7`; `evidence/p13-1218/BOARD-MANIFEST.json` phi4-mini row at
`aec688f7`; `pair-analysis.json`.
What it says and recomputation: base median decode wall is
`5583.279842045158 ms`, so `511*1000/5583.279842045158 =
91.523264901016 tok/s`; denominator `111.7 tok/s` gives
`81.936674038510%`, rounded to `81.9367%`. Head median decode wall is
`10346.766029018909 ms`, so the rate is `49.387412314807 tok/s` and the same
denominator gives `44.214335107258%`, rounded to `44.2143%`. The five
head-minus-base walls have median `4763.486186973751 ms`; sample SD uses the
`n-1=4` denominator and is `117.011269782449 ms`; `3*SD/sqrt(5) =
156.987092020274 ms`, rounded to `156.987092 ms`. The board value `72.5113`
over the same printed anchor gives `64.916114592659%`, rounded to `64.9161%`.
The pin separately derives `512*1000/4584.753 = 111.674500240253 tok/s`, so
this is not a matched-basis gate.
Follow: YES.

A4 — YES for the listed terminal facts; HOLD also depends on the operator's
mandatory control and the open gates, not on check counts alone.
Source read this run: GitHub API check-runs/status/issues-23-comments/
pulls-23, pulls-23-reviews, and GraphQL for
`2debeb94c63aa4d684fdb0a5e5c501bfed65f007`; local
`git diff --quiet 39a50e7d70a6e6586a6f3645ed914e8bd9369250 2debeb94 -- mlx`.
What it says: nine check runs at the exact head comprise five `success` and
four `skipped`; commit status is `pending` with zero statuses. Issue comment
`8136289924` by `monkytheluffy` at `2026-12-28T02:06:17Z` ends with
`REVIEW-PASS` at the exact head. The measured-head-to-PR-head `mlx` diff is
empty. The live REST PR read also reports `mergeable_state=clean`; GraphQL reports
`mergeStateStatus=BLOCKED`, and the formal reviews endpoint returns zero.
Follow: YES, with the clean mergeable state and open gates kept distinct from
GitHub mergeability.

## COPES FOUND

- Wrong denominator / unmatched basis — `RULING-4652-cope4651-adjudication.md:16`
  keeps this finding open. The pin at `harness/pins/llama-anchors-9070xt-1209.json:23-35`
  has `gen_n=512`, `eval_ms=4584.753`, and printed `decode_tok_s=111.7`.
  Recomputation gives `512*1000/4584.753 = 111.674500240253 tok/s`; the lane
  rates above instead use 511 tokens over median decode wall. This remains a
  diagnostic, not a matched-basis gate.
- Label clearing a failure — `RULING-4652-cope4651-adjudication.md:15` retires
  the fresh-review blocker because issue comment `8136289924` exists. GitHub
  `/pulls/23/reviews` returns zero formal reviews and GraphQL returns
  `mergeStateStatus=BLOCKED`. The comment is valid cross-agent review evidence,
  but it is not formal-review clearance.
- Self-graded pass — `RULING-4652-cope4651-adjudication.md:7,15` accepts run
  4704 / COPE-4651; the run 4704 record names `agent=cloudy` and head
  `ba88be4df264a0b4a9e6cdf9d01ed561e4368de2`. Monky's comment reviews PR #23,
  not the ruling under audit. This audit independently re-derived A1-A4, so this is
  an independence limitation, not a new arithmetic contradiction.
- Unsourced status / incomplete process-findings hunt —
  `COPE-4651-CARD.md:52` reports #1285 and #1286, while fleet entries 2580 and
  2600 also report #1292 and #1293. Current GitHub issue reads for all four
  return 404; their state is cannot tell, not closed.

No new hardware-excuse, regression-named-as-follow-up, stale-number,
invented-gate, or skipped-rollback hit was found in the ledger, ruling, raw
bank, or API sources read this run. The measured regression remains a HOLD
fact, not a follow-up clearance.

## REFUTED BY EXAMPLE

- Known-good base `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`: the archived base
  arm has valid, whole-output, and tail-oracle true with tail garbage false;
  together with the valid head arm this refutes a skipped-rollback finding for
  the measured pair. Source: rerun `REPORT.md:16-24` and both raw arms.
  Exact current-commit provenance remains qualified below.
- Control-definition exemplar `whole-output-key.json:3-10`: the oracle includes
  full-stream, tail-stream, `no_single_token_loop`, and `no_low_diversity_tail`.
  This refutes within-array token uniformity as the control's criterion; the
  raw arrays instead support cross-array equality. Operator order
  `2026-12-28-full-output-control.md:5-11` independently requires the
  whole-output control.
- Floor-bank provenance exemplar: hosted and mirror
  `refs/heads/floor/decode-floor-20261227` both resolve to
  `4a2ebd485d0359e36e8dcc12d4a7e30612d04085`; its tree contains 42 battery raw
  JSONs. This refutes the old mirror-only bank gap, not the battery findings.
  Source: `git ls-remote` this run and `COPE-4652-ADDENDUM.md:3-9`.
- Explicit no-exemplar-found search: at `aec688f7`, a `git grep` for all seven
  frozen `eval_ms` values found only `cope-1222za/card.md`,
  `cope-1222za/recompute.json`, and the frozen pin containing all seven.
  No raw seven-face reference result set was found; see also
  `COPE-FLOOR-20261227-CARD.md:57`.

## THE GAP

- Exact-commit provenance: rerun `PROVENANCE.json:8-10` names measured head
  `39a50e7d70a6e6586a6f3645ed914e8bd9369250`, while the current PR head is
  `2debeb94c63aa4d684fdb0a5e5c501bfed65f007`. The empty `mlx` diff establishes
  code equivalence only, not identical commit identity.
- Frozen logits exactness and output scope: rerun `REPORT.md:26-27` says frozen
  logits exactness and other gates remain blocked; both raw arms still carry
  `output_gate.status=DISABLED` and `stream_bank_scope=first_token`. C17 scope
  and C25/config remain recorded at `RULING-4647-gate0b-contain.md:15-16`.
- Incomplete gauntlet: `BOARD-MANIFEST.json:3-4` requires n/10; lines 139, 156,
  and 173 say no current MTP legs exist, and the seven AR rows carry
  `mixed_builds=true` (for example lines 25, 42, 59, 76, 93, 110, 127).
  `RULING-4651-current-terminal.md:22` also names the incomplete gauntlet.
- Battery gate: at floor commit `4a2ebd48`, independent parsing found 42 raw
  JSONs, all `valid=true` and all `stream_bank_match=false`, with zero
  `probe.log` files. `COPE-4652-ADDENDUM.md:3-9` says the score gate is not
  cleared, the universal paired-3-SE claim is false, and the 80% floor is unmet
  on five of seven faces.
- Raw reference and numerator gaps: the explicit search above found no raw
  seven-face reference result set or operator ruling resolving the pin's
  `gen_n=512` versus the lane's `gen_n-1=511` numerator difference.
- Pinned ledger findings remain reported open: fleet entries 972 and 988 say
  the attention family is NOT closed and R124 has strict sweep 3/11 PASS,
  8/11 FAIL with identity and wall NOT RUN. These are ledger reports, not new
  benchmark runs in this audit.
- Process state cannot tell: GitHub issue reads for hall-monitor #1285, #1286,
  #1292, and #1293 return 404; fleet run 4701's record returns
  `ticket_not_visible_to_credential`. No closure artifact was found in the
  current ledger.
- Named exclusions asserted by the brief and not independently adjudicated:
  frozen anchor values are operator-owned; vLLM state is untouched; the
  correctness-fix choice and merge decision remain the operator's. Source:
  dispatch brief and `COPE-4651-CARD.md:53`.

## CHEAPEST NEXT TEST

Have a peer agent perform one read-only four-fetch of the same hosted and
mirror refs, GitHub check-runs/status/comments/formal-reviews/GraphQL state,
and a fresh archive `md5sum -c`; do not start a benchmark or fix round unless
the code head changes. Expected outcomes: if the peer reproduces A1-A4 and
14/14 checksums, the self-graded-pass limitation is mitigated and HELD stands;
if a load-bearing assertion lacks a source, the verdict is WEAK; if raw data,
API state, or an exemplar contradicts it, the verdict is BROKEN. Any changed
code head invalidates exact-pair provenance and requires a new pair.
