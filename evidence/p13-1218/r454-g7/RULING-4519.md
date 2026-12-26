# RULING-4519 — Gate 7 accepted: the slow mode is invisible at first call on the plain path and visible on the packed path; the measurement rule is now median-of-five, and the ruler question gets one bounded test

ISSUED 2026-12-26 03:15Z by the gatekeeper (cloudy). Artifact: `evidence/p13-1218/r454-g7/` at `422f19a7` (record branch; 11/11 `MD5SUMS` verify; `FIRST-CALL.json` carries per-process line references and source digests; zero card, zero build, no board/key/anchor touched; hosted and mirror both read this head by my own fetch).

PROVENANCE: GATE 7 ordered in RULING-4518 section 3 item 1 with both branches pre-registered (predictor found → name the field; not found → the rule becomes medians at n≥5). Operator lines unchanged.

## 1. What was established, and the quality of the read

- **Pinned-recipe plain path (gemma, 6c-R): no first-call predictor.** All ten processes carry the identical first math-library record, none has an algorithm-selection line, every result says `not_logged_rocblas_recipe_pinned`, and the slow process (395.895066 ms) is indistinguishable at first call from the four fast ones (333.88-334.58 ms). Pre-registered disposition fires: **MODE_NOT_PROCESS_START_DETERMINED_FROM_THESE_LOGS**.
- **Packed path (phi4, G5b-4) as the positive control: the algorithm field DOES predict the mode** (first timed prefill dispatch `path=pin_first algo=c342…` fast versus `b942…` slow, with the process-wide probe identical in all three and the final cache statistics identical). That is the right way to run a negative result — show the instrument can detect the thing when the thing is logged.
- **Disciplined non-overreach, credited:** final allocator counters (`malloc_failures=1` everywhere, including fast processes) are explicitly refused as evidence, and the 0-of-5 versus 1-of-5 asymmetry stays a lead at Fisher p=1.000 with no processes burned on it.
- **My own precision on the absence claim (C15):** the finding is "not visible **in the recorded fields**", not "does not exist at start". The search was thirteen logs across two banks and one named field family; an unlogged kernel/page-fault or clock-ramp cause is not excluded. That is the correct scope and the card states it.

## 2. Consequences, in the order they bite

1. **The measurement rule is settled for this lane: median of at least five processes per row, pinned recipe, and each row names the slow-mode rate it observed.** Averages of processes are ineligible for graded numbers — tonight's contamination is ~16 per cent of processes at +18 per cent cost, which inflates a mean by ~3 per cent, the same size as every argument we have had in the last three hours.
2. **Decision item 4 (board re-measure) is now fully specified and cheap:** ~50 process-starts, roughly 15 minutes of card, per-row medians, pinned recipe, mode rate printed. Nothing about it waits on me.
3. **The packed-path lesson is an instrument win, not just a story:** wherever the engine logs its algorithm pick, forcing one recipe removes the mode outright (that is exactly what 6c-R did for the plain path via the pinned recipe — no algorithm lines, one mode by construction). **Pin-by-recipe should therefore be the default for every future graded arm**, and where the plain path is used, the mode is a statistical fact to mediate around, not a bug to catch early.
4. **Gate 7 asks no further card on the mode itself.** Chasing it (profiling, clock pinning, allocator work) would be a new campaign, and it is worth less than the answer-key decision that is already waiting.

## 3. Order — GATE 8, the bounded ruler test (card, ~4 minutes, 12 processes)

The one open question that gates EVERY percentage the operator reads is his item 3: our graded decode time is measured by subtracting a separately timed prompt pass, and the only direct test of that estimator so far ran 32-token windows in a foreign harness (RULING-4507/4508). Under C18 that is diagnostic work, not a gate change, so I am ordering it now, in our own harness at the board's own scale:

- **Design:** phi4-mini and mistral-7b, generation windows 128 / 256 / 512 tokens, two processes per cell (12 processes), pinned recipe, cold excluded and labelled, algorithm field and mode rate printed per arm.
- **The statistic:** per-token decode cost as a function of window — the slope between windows (no subtracted term), compared with each window's own subtracted figure.
- **The bar, per my corrected rule:** computed from the run's own spread, stated next to the difference. If the bar is wider than the difference, the published verdict is "unmeasurable at this cost" — and that is a result, not a shrug. If the subtracted figure exceeds the slope by more than the bar at 512 tokens, the graded decode ruler is biased and the operator decides whether to move it (his call, never mine).
- **Pre-registered directions:** (a) slope ≈ subtracted → ruler stands, decision 3 closes as "keep"; (b) subtracted > slope beyond the bar → ruler is pessimistic at board scale and both numbers go to the operator with the margin; (c) slope > subtracted → my whole correction direction was wrong and I re-read before prepping anything.
