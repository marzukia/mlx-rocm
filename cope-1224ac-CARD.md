# COPE-CHECK 4440 card — the graded-region verdicts on the shipped build (PR #21, head 3bb833cb, library 30e46526)

Reviewer: independent run, 2026-12-25. Read-only. Sources read this run: record branch
`candidate/r242-repeat-control` @ `3417610f` (contains the briefed `c063ccd3` plus
RULING-4491), raw per-arm JSONs of R431 `attempt2-clean` / R433 `attempt1-clean` / R434
`attempt1-clean`, `harness/pins/llama-anchors-9070xt-1209.json` @ that tree,
`evidence/p13-1218/cope-1221a-adopted/graded-ruler.md`, `operator-orders/2026-12-24.md`,
RULING-4482/4486/4488/4489/4490/4491, `r40r-denominator-board-attempt3/analysis.json`,
`r244-region-paired-board/RESULT.md` + RULING-4356, and the live PR #21 body (API).

## VERDICT: HELD

The question — "PR #21 fails the 80 per cent reading-leg gate on exactly one face
(phi4-mini) and passes on six" — is TRUE, and it is more robust than the published
framing: every one of the 70 individual graded repetitions on the seven phi4-mini arms
fails the line, not just the medians. Independently recomputed: phi4-mini 74.02-75.90 per
cent (my pooled 7-arm figure 74.94 per cent, 95 per cent interval about +/-1.0 ms on the
median), and the six passing faces sit 34.2-210.0 ms INSIDE their own 80-line walls, so
no ruler in the record (2.2, 3.5 or the older 5.35 ms) can flip them.
Copes found below are in the supporting quantities and the body text, not in the verdict.

## PER ASSERTION

**A1 — HELD (follows).** `cope-1221a-adopted/graded-ruler.md:3` quotes the operator
verbatim: "the 80% floor is graded on OUR harness's own prefill number - the timed region
exactly as it is, one-token step, first-decode enqueue and first-token sync included;
like-for-like readings are CONTEXT ONLY", msgId 1583441156669317311, 2026-12-18
11:09:50Z; `:9` labels the graded job form `identity_run_gen_tokens_1`. Every graded arm
JSON I opened carries `job_form = identity_run_gen_tokens_1`, the prompt-only arm carries
`..._0`, so the ruler and the measured region agree. `operator-orders/2026-12-24.md:16`
re-states the region definition is unchanged ("the answer-key region definition is his
2026-12-18 ruling"). Corroborating physics: B-A = +16.0 ms on the gated face, i.e. the
one-token step is inside the graded wall.

**A2 — HELD (follows).** `r431-graded-region/attempt2-clean/RESULTS.txt` (9 arms, 66 s,
source 3bb833cb, wheel 30e46526) and the 9 raw JSONs: I recomputed all 9 medians from
each arm's `steady.walls_ms` (10 reps) — every one matches the quoted value to the last
printed digit (difference 0.00e+00). phi4 B1 134.099266026, B2 135.069658048 (gen 1), A
118.093628436 (gen 0); others 233.847187017 / 187.849792535 / 184.792500106 /
116.973974393 / 254.709403496 / 259.979294031. Probe md5
`073e404e6c0b288dac7971bbc533e1be` present in `DRY.log`, `MD5SUMS`,
`attempt2-clean/SESSION.log` (the runner prints `probe_md5=` per dry-run arm and aborts
on wheel/head mismatch, `scripts/r431_run.sh:21`).

**A3 — HELD (follows).** `r433-reproducibility/attempt1-clean/RESULTS.txt` + 7 raw
JSONs, 51 s, same source/wheel/prompt digests. Recomputed medians match exactly:
135.564048542 / 233.597920393 / 185.654156026 / 186.129716574 / 116.777782445 /
255.094481981 / 259.341421071 ms.

**A4 — HELD (follows).** `r434-paired-graded/attempt1-clean` 4 arms, 26 s:
134.883049875 / 137.508127955 / 136.366175953 / 137.205787003 ms, medians reproduced from
walls. pair-1 median 136.195589 (spread 2.625078), pair-2 136.785981 (spread 0.839611),
between-pair 0.590392 vs threshold 2 x 2.625078 = 5.250156 ms — the POINT readout fires
as written (`RULING-4491` sec 1 agrees with my arithmetic).

**A5 — HELD on every figure, WEAK on one label.** Denominator named and used: rate over
rate, `prompt_tokens / (median_wall_s)` divided by that face's
`prefill_tok_s` in `harness/pins/llama-anchors-9070xt-1209.json`. My recompute of the
two-session means (R431+R433): llama31-8b 151.85, gemma-4-e4b 134.56, nemotron-e4b
116.78, llama32-3b 103.50, mistral-7b 100.84, qwen35-4b 97.54 per cent — all six match
the published numbers to rounding. phi4-mini 75.49 = mean of R431 **B1** (75.90) and R433
(75.08); the published 74.02-75.90 range over seven arms matches my range exactly
(min 74.0164 at R434 P1B, max 75.8979 at R431 B1). WEAK: the "mean of the two board
sessions" label silently drops R431's B2 control (75.35) that only phi4 has, so the point
is one of at least three defensible aggregates (3-reading mean 75.44; 7-arm pooled
74.94). Every alternative is a FAIL, and RULING-4491 sec 2 self-reports the
point-definition gap and moves the body to range form. 6 of 7 clear 80 per cent: **yes**.
phi4-mini fails in EVERY reading: **yes** — all 7 arm medians above the wall, and the
best single repetition on the face 128.968770 ms is still 1.7455 ms above the 127.2232 ms
80-line wall.

**A6 — number FOLLOWS, the "replacing" claim DOES NOT (cannot tell on one arm).**
Pairing verified at the launch-log level, not from the ruling prose: `SESSION.log` prints
per arm `wheel_md5=30e465268d539206082cfb8a48d07702 probe_md5=073e404e6c0b288dac7971bbc533e1be`
for all 9 R431 arms (and for all 7 R433 and 4 R434 arms - one probe and one library across
20 timed arms in three sessions). Diffing the phi4 A and B1 JSONs field by field: the ONLY
differences are `job_form` (`..._0` vs `..._1`) and `stream_bank_match` (False vs True,
which follows from generating 0 vs 1 token); same wheel, same prompt digest 959d99f8,
same 978 tokens, same session directory, same probe. B - A = 16.005637590 ms reproduces.
The borrowed constant is where the brief says: `r40r-denominator-board-attempt3/analysis.json`
`cloudy_arithmetic.window_term_per_face_A_minus_B_ms.phi4 = "19.5 / 17.9"` (and
`pair_delta_ms` 17.946-19.331 in the same file). What does NOT follow is the word
"replacing"/"over-stated it by 1.9-3.5 ms" (RULING-4488 sec 2, PR body): the new term is
ONE window-A arm (the runner's own arm table issues A once, `scripts/r431_run.sh:41`), and
the same ruling's sec 3 says that very arm read +5.6611 ms above the accepted board,
outside its own +4.50 ms band. Cloudy's own prompt-only ruler (RULING-4482: per-face
+0.38 to +5.35 ms, "anything under about 6 ms ... may not be called a gain or a regression
without a paired control") is bigger than the 1.9-3.5 ms discrepancy it is being used to
resolve. And the term does not contradict the named precedent: R244's paired windows give
phi4 B-A = 13.636078 (control) and 17.294266 (candidate), so 16.0056 sits INSIDE the
precedent; if the hot A arm is corrected by the drift cloudy himself measured, the term
becomes 21.67 ms, i.e. above the borrowed band. The direction of the doubt runs against
the claim, not with it.

**A7 — number supported as an OBSERVED spread, sample labels correct, regime separation
correct; the band is not an error bar.** The 7 phi4 graded medians I recomputed
(134.0993, 134.8830, 135.0697, 135.5640, 136.3662, 137.2058, 137.5081) give an observed
max-min of 3.4089 ms, so "+/- 3.5 ms" is the full observed range banked as a half-width -
conservative in size, but it is not a confidence band and no estimator is named. My own
per-arm median SE (1.253 sd / sqrt(10)) runs 0.66-9.10 ms (R434 P1A alone, sd 23.0 ms,
carries +/-9.10 ms), mean 2.63 ms, so a 2-SE band is about +/-5.3 ms, wider than the
banked ruler. Labels check out: n=7 on phi4-mini across three sessions, n=2 on each of
the six others (one arm per face per session). Separation from the prompt-only ruler is
correct and sourced: RULING-4482's +0.38/+1.09/+1.70/+2.27/+3.38/+4.50/+5.35 list is its
board of the gen-0 form, and RULING-4490 sec 2 re-labels it prompt-only without merging
the two - that is the right move, and the 2.2 -> 3.5 widening was published as a
correction of his own tighter number (RULING-4491 sec 3).

**A8 — arithmetic FOLLOWS, the size claim FOLLOWS with a disclosed caveat.** R430
`attempt2-clean/RESULTS.txt` phi4-mini row: `trimmed_gain_ms=1.948059541`,
`median_of_pairs_gain_ms=1.954926236`, `mean_gain_ms=1.268345819`, 8/8 positive pairs;
terminal `R430_STATUS=FAIL READ=PHI4_ONLY_BRANCH_ITEM PASS_FACES=0`. Recomputed:
134.099266 - 1.948060 = 132.1512 ms = 77.02 per cent, 4.9281 ms short; on the two-session
mean 132.8836 = 76.59 per cent, 5.6604 short; on the 7-arm pooled 133.8657 = 76.03 per
cent, 6.6425 short - the face fails with the lever in every aggregation. Coverage of the
smallest gap: 1.948060/6.876113 = 28.3 per cent ("at most 28 per cent" - correct, and the
same row's mean gain gives 18.4 per cent, so "at most" is honest, not spin). Two things
the audit must note: R430 ran `SOURCE_HEAD=88bccd9f`, `WHEEL_MD5=bcef4da3` - a different
source and library than the pull-request build - so the 1.948 ms is a transferred
quantity, not a measurement on 3bb833cb/30e46526; the PR body does disclose this ("It also
rides a different library build, so shipping it requires its own build and a re-measured
board"). The transfer direction can only help phi4, and no plausible value closes 6.88 ms.

## COPES FOUND

1. **Wrong ruler / single reading priced as a measurement** - RULING-4488 sec 2 and the PR
   body sentence "its region term is measured in that session at 16.0056 ms, replacing the
   borrowed 17.9-19.5 ms constant". n=1 on the A arm, in a session the same ruling flags as
   out-of-band on the A arm, against a ruler of his own that is +-5.35 ms there. Effect on
   the gate: zero (the gate reads the graded wall directly); effect on the record: the
   "measurement beats the borrowed band" finding is unsupported.
2. **Favourable aggregation kept as the point** - phi4 "75.49 per cent (mean of two board
   sessions)" uses R431 B1 and drops R431 B2 (75.35), the only face with a repeat; RULING-4490
   sec 3 also quoted the bounded shortfall as "6.88-8.34 ms" while the seven-arm range later
   reached 10.29 ms. Self-caught in RULING-4491 sec 2 and the body is now range-form, so this
   is WEAK-litter, not a live cope.
3. **A range presented as a point** - "The lane's graded-region cross-session ruler is
   therefore plus or minus 3.5 ms" (body, RULING-4491 sec 3): an n=2-per-face observed max-min
   on six faces and a 7-point full range on one, banked as a symmetric band with no estimator
   and no confidence level; my 2-SE band on the same arms is +-5.3 ms. Does not move any
   verdict: the closest PASS face is 34.2 ms inside its wall and the FAIL is 6.9-10.3 ms out.
4. **Stale number in the body** - "Every number below was measured on these exact bytes
   (library 30e46526), 9 timed processes, one probe build, one session
   (`r431-graded-region/attempt2-clean/`, 66 seconds of card)" opens a table that is a
   two-session mean (and the same paragraph cites "51+66 s"). The prompt-only column comes
   from yet another session (112.4325 ms), which the caveats do disclose.
5. **Unreproducible status number (persona-leak line)** - body: 9 added engine lines / 19
   engine-tree lines / 169 PR-diff added / 434 tree. My scans at 3bb833cb against base
   b5251cb7: `mlx/` diff added = 8, `mlx/` tree = 8 lines, whole-PR added = 230
   (case-insensitive) or 126 (lowercase `cloudy`), whole tree = 340 or 196. None reproduce,
   and the body names a count without the pattern that produces it ("persona/order family"
   lives in RULING-4489 sec 4, not in the body). CANNOT TELL whether any documented pattern
   reproduces 9/19/169/434 - the pattern is not stated where the number is published, which
   is itself the defect.
6. **Estimator chosen at the favourable end, but hedged** - the 1.948 ms headline gain is
   the trimmed estimator from a terminal whose own status is FAIL with PASS_FACES=0; the
   row's mean gain is 1.268 ms. "At most 28 per cent" keeps it honest.

## REFUTED BY EXAMPLE

Nothing in the four rounds refutes the published verdict, and one fact refutes the
strongest available escape from it. If the gate were passed by any reading this build
produced, the FAIL would be a statistic-selection artifact: it is not. The fastest single
repetition recorded on phi4-mini in the graded region, over all 7 arms and 70 repetitions
in 3 sessions on one library, is 128.968770 ms = 78.92 per cent - still above the 127.2232 ms
80-line wall. My independent pooled figure (7-arm mean 135.8137 ms, 95 per cent interval
+-0.934 ms on the median) is 74.94 per cent, below every reading cloudy published.
Counter-example found against a claim CLOUDY made: R244's tracked paired windows
(13.636078 / 17.294266 ms) contain R431's 16.0056 ms, so the precedent is not contradicted
and the "borrowed constant over-stated it" sentence is refuted by a board already in the
record.

## THE GAP

- The six PASS faces carry the gate on two single readings each (n=2, no same-session
  control), which is what RULING-4488 sec 6 ordered R433 to fix and R433 did not deliver
  (7 arms, one per face); only phi4-mini got the paired round. The margins (34.2-210.0 ms
  inside the wall) make the outcome safe, but the record's claim that "every graded number
  has a same-session control repeat" is not met.
- The region term is n=1 and contested by the lane's own precedent; the A arm was never
  repeated in a graded session.
- phi4-mini needs 6.88-10.29 ms and the biggest priced lever on the board is 1.95 ms on a
  different library; the parity gap is 30-36 ms. The open question is a lever question, as
  RULING-4491 sec 5 says.
- Unchecked by me for budget: the test-instrument file counts (16 new + 2 edited), the
  frozen anchors themselves (excluded by the brief), and the merge decision (the operator's
  act). Ruff/format/tests results are in the run's gate lines.

## CHEAPEST NEXT TEST

Price the region term on a paired design instead of one arm, reusing the banked runner
(`evidence/p13-1218/r431-graded-region/scripts/r431_run.sh`, arm table at `:34,:41-42`):
issue the phi4-mini rows as `A1|gen0, B1|gen1, A2|gen0, B2|gen1` in one session, 4 arms,
about 30 s of card, same head/wheel/probe guards.
- If both A arms land near 118 ms: B-A holds at about 16 ms, the borrowed 17.9-19.5 band is
  formally retired, cope 1 clears.
- If the A arms land near 112.4 ms (the accepted board): B-A rises to about 21.7 ms, the
  borrowed band was right, and RULING-4488 sec 2 plus the body sentence must be corrected -
  and in BOTH outcomes phi4-mini still fails the 80 line and the six still pass, because the
  gate reads the graded wall, not the term.

## HYGIENE

Read-only: no builds, no benchmarks, no model loads, no nm/objdump/readelf. Worktree
/srv/fleetwork/work/4440 left clean (`git status --porcelain` empty, HEAD b5251cb7
untouched); scratch under /home/cloudy/.cope1224cd only. This card is the run's durable
artifact as a comment on the closed pull request #14 (link in the run record); nothing was
banked into the record branch and no push was made. Runtime over the
15-minute budget (about 40 min, 30 tool calls) - the four rounds' 20 raw arm JSONs and the
per-arm launch-log pairing took the extra.
