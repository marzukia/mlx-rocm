# R4955 cope-check card — run 4957

VERDICT: BROKEN

The terminal measurements and the R4949-to-R4955 correction hold. The assertion that hosted and mirror share record head 9729a99e is contradicted by the mirror, and the active state of the next
A/B is not independently sourced.

## PER ASSERTION

1. FOLLOWS: YES. Read 9729a99e:evidence/p13-1218/r4955/R4955-TERMINAL-CARD.md (55 lines), the
   downloaded https://drop.junkyard.sh/r4955-payload (45,781,147 bytes; MD5
   671a7c35b00cc1b8cf95fdacf4fabdee; 1,138 archive entries), out/analysis.json, out/driver.log,
   out/finalize.log and driver-outer.log. The card says NO PERFORMANCE CLAIM and neutral. The raw
   analysis has neutral=true and empty gains/regressions in both verdict objects. Driver lines say
   COUNT windowA=70/70 battery=70/70 mtp=150/150 and DONE/FINALIZE rc=0 at 2027-01-01 04:38:55Z.
   Independent archive denominators: window-A = 2 arms x 5 rounds x 7 faces = 70 result files;
   battery raw = 2 x 5 x 7 = 70 result files (70 summary copies excluded); MTP =
   2 x 5 x 3 k x 5 runs = 150 result files. All 17 leg deltas are inside their recomputed base-spread
   bars, so raw gains=0 and regressions=0; gated gains/regressions are also empty. Battery stream
   true=7/7; MTP stream true=3/3. Across both arms, stream_8 and tokens_8 are true 14/14, logits_sha256
   false 14/14 (all seven faces), and prompt_sha256 false only for llama32-3b (2/14 arm-face entries;
   the other 12 are true). Percent denominators for the leg checks are the corresponding base
   median; bar denominators are that same base median, with numerator base steady_max-base steady_min.

2. FOLLOWS: YES. Recomputed R4955 battery deltas as (cand median-base median)/base median x 100:
   gemma-4-e4b = (8461.4428258501-8460.23852005601)/8460.23852005601 x 100 =
   +0.014234892% (card +0.014%); nemotron-e4b =
   (8451.589251868427-8462.508408818394)/8462.508408818394 x 100 = -0.129029791% (card -0.129%).
   The corresponding bars use base steady spread divided by the same base median: gemma
   42.26623149588704/8460.23852005601 x 100 = 0.499586760% (card 0.500%); nemotron
   33.621168229729/8462.508408818394 x 100 = 0.397295537% (card 0.397%). Both are within bar and
   stream_match=true. As a contrary/known-bad control, the separately downloaded R4949 payload gives
   gemma (9377.44776159525-8458.217702340335)/8458.217702340335 x 100 = +10.867893114% and nemotron
   (9380.300355143845-8459.759590215981)/8459.759590215981 x 100 = +10.881405732%; both exceed their
   own base-spread bars and stream_match=false, with battery stream true=4/7. Thus “resolved” is
   measurement-supported, not merely a clearing label.

3. FOLLOWS: NO. Fresh ls-remote reads: origin refs/heads/candidate/r242-repeat-control =
   9729a99e8541b8e3f069bead205628e77714b429, but box refs/heads/candidate/r242-repeat-control =
   98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a, not the asserted common record head. Both origin and box
   refs/heads/candidate/packed-unpacked-logits-ab = def837d62b47c7724a214c6cce86abdec73148cd.
   GitHub PR API read in this run returned open_count=1: PR #23, head
   1aea7c32ca6caf222461c09082c18c3a3a0e1d02. The code-head and PR portions hold; the hosted+mirror
   record-head portion does not.

4. FOLLOWS: CANNOT TELL for the active state (the order itself follows). GET
   /api/fleet/memory/mlx-rocm returned entries 3370 and 3373. Entry 3370 records the next-lever order:
   matched-build packed-versus-unpacked logits A/B from def837d62, only
   MLX_ROCM_PACKED_WORD_OUTPUT toggled, frozen pins, 70/70/150 battery and hosted+mirror evidence.
   Entry 3373 records “Jimmy run 4956 active” from def837d62. The high-ROI brief at
   98c9ffe9:evidence/p13-1218/briefs/2026-12-29-high-roi-decode-work.md contains the quoted operator
   priorities and packed/full-width logits scope; it is unchanged at 9729a99e. Both frozen pin files
   have identical blob IDs at 98c9ffe9, def837d62 and 9729a99e. However, 3373 is cloudy-authored
   memory, not a Jimmy/run-API source read in this run, so actual active state is cannot tell. The specific A/B remains cloudy's proposal, not an operator gate, as excluded in the brief.

## COPES FOUND

- Stale number / remote-ref mismatch: assertion 3 says hosted+mirror record head 9729a99e; box still
  resolves the same record branch to 98c9ffe9.
- Unsourced status and self-sourced active state: assertion 4's “run 4956 active” is only in cloudy's
  own memory entry 3373; the named high-ROI brief proves the operator priorities, not the run state.
- No footnote-clearing of the exactness failures was found: the card expressly makes NO PERFORMANCE
  CLAIM and keeps the banked logits/llama32 prompt mismatches under RULING-4808. The raw regressions
  are independently resolved, not renamed as a follow-up.

## REFUTED BY EXAMPLE

RULING-4808 and the known-good 98c9ffe9/def837d62 exemplar refute any stronger interpretation that
zero raw regressions is a performance pass: RULING-4808 holds a completed run when exactness/stream
controls fail. R4955's own NO PERFORMANCE CLAIM survives because it does not make that stronger
claim. The known-good-to-code-head diff contains only the two r4948 evidence/test files; qmm.hip and
both frozen pin files are unchanged.

## THE GAP

The mirror record branch has not been advanced to the audited record head. Actual run-4956 active
state also lacks an independent doer/run source in this audit. The payload does not contain separate
ruff, CI or targeted-test logs; this audit runs the required gates rather than treating the terminal
card's summary as proof.

## CHEAPEST NEXT TEST

Re-read `git ls-remote box refs/heads/candidate/r242-repeat-control` after the record branch is
synchronized. Expected: 9729a99e8541b8e3f069bead205628e77714b429, which would remove the stale-ref
finding; if it remains 98c9ffe9a8ee72c5e84d4222e80a9a2961b6aa9a, assertion 3 remains false. The
active-state gap is settled separately by a Jimmy/run-API read naming run 4956 and def837d62.

## GATES AND DRY CONTROL

- gates: ruff check ✓ rc=0 (`ruff check harness scripts`; “All checks passed!”).
- gates: ruff format --check ✓ rc=0 (`ruff format --check harness scripts`; 117 files already formatted).
- gates: targeted tests ✗ rc=1 (`timeout 120 python -m pytest -q python/tests/test_quantized.py`;
  `/usr/bin/python: No module named pytest`; no test executed).
- DRY negative control for the new raw-count check: good archive counts were (windowA, battery raw,
  MTP) = (70, 70, 150). Removing one raw battery path deliberately produced (70, 69, 150), and the
  check detected it; bad-case control passed. This is a scratch check, not a repository test pass.

## CURRENT READ — 2027-01-01 05:46Z

The original BROKEN verdict is preserved above. Current reads supersede its mirror-ref and active-state findings: hosted and mirror candidate/r242-repeat-control both resolve 9729a99e8541b8e3f069bead205628e77714b429, and Jimmy run 4956 is independently active from def837d62b47c7724a214c6cce86abdec73148cd. Targeted tests did not execute because pytest is missing; no targeted-test pass is claimed. PR #23 remains blocked; no merge, deploy, database edit, history rewrite or vLLM change is authorized.
