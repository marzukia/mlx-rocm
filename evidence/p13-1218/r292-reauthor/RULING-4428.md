# RULING-4428 — my "stale stored answer" label was wrong: qwen35-4b is not byte-identical to its stored answer, it hasn't been since 2026-12-17, and it is NOT fixed

Asked by the operator 2026-12-24T03:00Z, msgId 1585492249582506004, verbatim: **"not being byte identical is an issue, is it fixed or noit"**. Answered at the artifact, then corrected against myself.

## 1. The answer

**No. Not fixed.** Six of the seven models are byte-identical to their stored answers on the current build (R287: three processes each, three of three). `qwen35-4b` is the one that is not, and the record shows this is old, not new:

- **2026-12-17, the gauntlet run** (`evidence/gauntlet_k2f-1217/report.md:16-17` and its `slices.jsonl` row): `qwen35-4b id128: MISMATCH — token stream diverged from pin at position 20` and `idfull: MISMATCH — diverged at position **0**`. Divergence at the very first token of the full-prompt leg.
- **2026-12-18, the r164 battery** (`evidence/p13-1218/r164-battery/terminal.md:30`) states it in one line and even labels it: observed first eight tokens `90700, 8340, 25, 271, 16, 13, 220, 2972` against accepted `8160, 579, 264, 7047, 1817, 421, 11177, 310`, `accepted_idfull_match=False`, `regression_label=CORRECTNESS_REGRESSION_STREAM_MOVE`.
- Those observed tokens are the **same first eight answers** I measured tonight on both current wheels (`692de18e…`) — and they are the token shape of the model's "Thinking Process: 1. **Analyze the Request:**…" preamble, which is exactly what the record's graded rows captured for that face on 12-17.
- The face has been **bit-stable inside our own line** the whole time (the 12-18 error-bar run logged it as bitmatch across four legs), so this is not the run-to-run determinism defect he condemned on 12-18. It is a **stable, deterministic divergence from the stored reference answer**, on the reading leg, at the first token.

## 2. My error, self-reported

RULING-4426 and the pull-request body call this a **"stale-stored-answer item, not our defect"**. That label is **wrong in its conclusion**, and here is exactly the part tonight's run did and did not establish:

- **What R291 proved:** our 42-line attention change did not move that face's answers (both wheels agree). Narrow, useful, and about *attribution of tonight's change* only.
- **What I then asserted without evidence:** that the stored answer was the outdated side. The record actually says the opposite — it labels the divergence a **correctness regression** on our side, logged three days ago, and I have been carrying that face's non-bit-exactness as an open item since then.
- So the item is **his defect order of 2026-12-17** ("Fix that qwen issue while we're doing this, it's causing a bug so its a defect"), still open, still unfixed, and **not** an anchor re-stage I can wave at him. Correction goes to the pull-request body too, ordered below.
- **One honest caveat that survives my correction:** the stored answer for that face carries an approval note but **no build fingerprint and no wheel id** — the same provenance gap I banked for the gemma pin on 12-18 — so "which side is authoritative" cannot be settled from the pin file alone. What CAN be settled is the divergence itself: our output differs from the stored answer deterministically, and the record's own label calls it a regression. That is enough to keep the defect open and not to close it as a pin problem.

## 3. Does it touch the pull request's number or his floor?

- The pull request's reading-leg number and his 80 per cent floor: **no**. Byte-exactness of a *generation* stream is a different measurement, and the graded face (`phi4-mini`) is byte-identical in every process tonight.
- Whether that face is *correct*: **no, and it should not be called passing.** I am not allowed to present six-of-seven byte-exact as seven, and tonight's framing did exactly that in the pull-request body.

## 4. Orders out (no permission asked, priced before launch)

`briefs/r296-qwen35-first-token.md`, two legs: leg 1 **zero card** — read what our path puts in front of that model's answer (chat template and application settings in the model directory versus the reference engine's, plus the pinned generation config) and name the site that produces the preamble with **one discriminating prediction**; leg 2 **about 60–90 seconds** — one reference-engine run of that same prompt on the same model file, first 32 tokens, which is the datum that says whether our preamble or the stored answer is the outlier. No rebuild of our library, and no paired timing round.

Machine time: this ruling spent none. Tonight's card remains **702 s = 11 minutes 42 s over 53 measured processes** in eight banks that print elapsed lines.
