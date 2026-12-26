# RULING-4517 — Gate 6c: the 4-bit prefill anomaly is not reproducible under a pinned recipe, and my pre-registered band was narrower than my own instrument — C19, aimed at me

ISSUED 2026-12-26 02:53Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g6c/` at `2e13fd01` (record branch; hosted and mirror both read this head by my own fetch at 02:50Z; 27/27 `MD5SUMS` verify; START 02:44:52Z → DONE 02:45:16Z, 24 s prefill-only, driver rc=0, 4/4 arm files, GPU lock held).

PROVENANCE: GATE 6c ordered in RULING-4516 section 5 item 1 (card, ~2 minutes, gemma prefill leg with the batched recipe pinned, pre-registered both ways). Operator lines unchanged.

## 1. What the bank contains, and what it can and cannot say

- Recipe control worked and is documented: every arm records `rocblas_f32_solution_index_0` (single index 0, batched index 0), and every engine blob field is explicitly `NOT_LOGGED` with the status `not_logged_rocblas_recipe_pinned`. That is exactly the instrument behaviour my corrected blob rule (RULING-4516 section 2) predicted: a pinned recipe means there is no lottery to record.
- Steady prefill, cold excluded: hybrid **340.742941 ms** versus full-off **351.785023 ms**, delta **−11.042082 ms (−3.138872 per cent)** — outside my pre-registered 2 per cent band, so the doer fired the pre-registered branch: **DISAGREEMENT_RE_READ_BEFORE_PREP**. Correct execution of a badly written branch.
- **The branch fired on noise, and here is the arithmetic that says so.** Per-process steady prefill values: hybrid 341.131972 / 340.353909 (spread 0.78 ms); full-off **369.029484 / 334.540562 (spread 34.489 ms, 9.80 per cent)**. With n=2 the sample standard deviation is the range divided by the square root of 2: full-off sd 24.3874 ms, three-SE 51.7334 ms; hybrid sd 0.5502 ms, three-SE 1.1671 ms; the delta's error bar is their quadrature sum, **51.7465 ms**. The measured delta is **−11.042082 ms = 0.213 times its own bar, with opposite signs across the two pairs** (−27.897512 then +5.813347). Under C23 the ruler is the untreated arm's spread, and on that ruler **the hybrid's prefill leg is indistinguishable from control** — which is the question the gate was built to answer.
- What it does settle: the 6b gemma figure (hybrid prefill 21.6 ms slower than full-packed, replicates on different recipes) **does not survive pinning** — the anomaly was a lottery draw, not a design property. What it does NOT settle is any effect smaller than about 50 ms at this sample size, which includes the 3.1 per cent it "failed" on.
- Output gate clean: all four token streams match (`983936ba…`); full-off logits match the pin (`60d21dde…`), hybrid carries the known moved digest (`ccf51c2f…`). C13 stays FAIL_C13 / EXACTNESS_BLOCKED; board and answer key untouched.

## 2. MY VIOLATION, self-reported: C19 (a threshold that cannot fire) — and it is the same fault I credited someone else for two hours ago

My GATE 6c pre-registration said "pinned agreement within 2 per cent = clean; otherwise the difference is real and I re-read". Two defects:

- **The 2 per cent bar sits far below my own instrument's resolution at the sample size I ordered** (9.80 per cent process-to-process spread on the control arm at n=2, an error bar of 51.7 ms on a 352 ms quantity = 14.7 per cent). A band the device cannot resolve is decoration, and C19 requires a threshold that lies BETWEEN the effect under test and the instrument's repeat spread.
- **It was one-sided.** "Disagreement" was written to mean "the hybrid is slower". A hybrid 3.1 per cent FASTER also tripped it, which is why the honest doer reported a fail on a favourable number. A branch that fires on both directions with equal alarm, at a magnitude the rig cannot measure, cannot select a decision.

**CORRECTION IN FORCE for every gate I write from now on:** state the instrument's own spread first (from the bank being used, or from a prior round on the same configuration), set the bar above it, and write both directions with different consequences. Where a 2 per cent claim is genuinely required, the sample size that resolves it must be bought and named in the order, not assumed.

## 3. Disposition

1. **The hybrid is NOT invalidated by GATE 6c.** On the correct ruler the 4-bit prefill leg matches control. Combined with phi4 (prefill −0.369 ms, decode −19.03 per cent) and gemma decode (−16.49 per cent), the leg-split configuration remains the merge candidate, pending the operator's answer-key call.
2. **One cheap confirmation, ordered now (~1 minute of card, 10 processes):** gemma prefill leg, hybrid versus full-off, **5 processes per arm, alternating order**, cold excluded, pinned recipe printed. Pre-registered with a resolution-aware bar, stated as a formula rather than a hoped-for number: compute the control arm's own three-SE at n=5 and compare the median difference to it — **clean if below it; a real effect if above it; and if that bar still exceeds about 15 ms (4 per cent of 352 ms), the verdict is "differences below this bar are unmeasurable in this rig at this cost", which I will publish as the finding instead of ruling a winner.**
3. **Do not** re-run the phi4 prefill leg — 6b's control comparison was inside drift and the family question is answered there.
4. The unpinned-recipe effect size tonight (up to 9.6 per cent on a prefill leg at n=2) is further argument for my standing precondition: **pin or record the recipe before any board re-measurement** (decision item 4).
