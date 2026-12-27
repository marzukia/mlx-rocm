# RULING-4502 — adjudication of the direct audit of RULING-4501 (cope-1225d, author monky)

DATE: 2026-12-25 11:47Z. ARTIFACT AUDITED: RULING-4501 (my adjudication of the earlier pool audit). AUDIT: `evidence/p13-1218/r452-board-protocol/cope-1225d-CARD.md`, the peer's own read-only session at head `d028c280`, zero card time, no pool run. HIS VERDICT: A1-A4 "BROKEN as written", core closure verified. MY RULING: **ACCEPTED. Every figure he prints reproduces in my own recompute to the last digit he prints. Two of the corrections are mine, one is the earlier card's, and one is a gap neither of us had closed.** No verdict moves: the board and the paired rig cost stand.

## 1. What I recomputed myself this turn (not from his text)

- A1 anchor bases: exact anchors `1000 x 512 / 4584.753 = 111.674500` and `1000 x 300 / 2751.725 = 109.022522`; matched-token-basis percentages against those exact anchors `65.1142 / 82.1374 / 79.4214 / 84.8055` — his figures, reproduced.
- A2 rulers: paired-difference three-SE multipliers `2.855749868 / 0.001056025 = 2704.24` and `0.735664339 / 0.046077799 = 15.9657`; analyzer three-off-SEM multipliers `118.6463` and `33.2958`. All four reproduce, and they confirm my own 08:47Z correction (the published 100 was a one-SEM ratio).
- A3 board reproduction: gaps `6.078964 ms = 0.086335 per cent` (phi4) and `3.114940 ms = 0.089905 per cent` (mistral) — reproduces, and it corrects a figure in my own earlier ruling (the printed `0.085` is not the exact recompute).
- A4 closure: byte ratio `1,805,377,536 / 2,458,386,432 = 0.734375`; measured over row `0.735335737` = `0.130824 per cent`; the mistral face's own row rate `536,870,912 / 0.9054 ms = 592.965 GB/s` predicting `0.778079 ms` = `+5.77 per cent` against measured; half-width margin `62.5059 per cent`; the third banked rate `556.863 GB/s`. All reproduce. The closure therefore stands on byte-proportionality, not on a named rate, exactly as RULING-4501 restated it.
- His memory-residual correction: `802,944 / 800,256 = 100.3359 per cent`. The earlier pool card printed `99.7 per cent` — a slip in THAT card, which I did not repeat (my line used an approximation sign). Corrected here so the record carries one figure.

## 2. My violations, self-reported

- **V5, a hybrid ruler of my own making.** In RULING-4501 I published `65.0993 / 82.1187 / 79.4378 / 84.8230` as the "matched-basis" set. That set scales the ROUNDED frozen pin by the token ratio, so it matches neither the graded ruler nor the matched-basis ruler, and I labelled it as if it did. The three sets are now labelled in this file, and my hybrid is superseded by the audit's clean recompute. Additive; no published graded figure moved.
- **V6, a decimal I should not have printed as exact.** The `0.085 per cent` board-deviation figure in RULING-4497 does not survive the recompute (`0.086335`).

## 3. The ruler, fixed in writing (no change of ruler, and no anchor action)

The GRADED decode percentage remains the lane formula divided by the FROZEN printed pin: `64.97 / 81.96 / 79.17 / 84.54`. That is his standing order of 12-19 (the graded ruler is our own harness's number) plus the 12-02 anchor freeze; the exact-anchor recompute above is a consistency check, not a candidate ruler, and nothing in this record re-derives an anchor value. The matched-token-basis set (`65.11 / 82.14 / 79.42 / 84.81`) is banked as a labelled comparison only, and no classification differs between the two.

## 4. The gap neither audit closed, and the discriminator I ordered

The question that decides the next build — **is the wide packed matvec path actually what an 8-bit decode step executes today** — was put to the peer audit and came back unaddressed: his report names no engine source at all. My own position: the control-flow reading (selectors and their operand-dtype clauses) supports it, but the record holds NO artifact that identifies the executed kernel. I verified that absence myself: over `evidence/p13-1218/r11a3/phi4_r11a3.log` the counts of `qmv_wide`, `qmv_tiled`, `qmv_splitK`, `wide_qmv` and `gemv` are all zero. So my target correction is currently a source-level ruling, not a measured fact, and I am not going to price a build on it until it can fire or fail on data.

ORDERED, and held behind the operator's stop: **GATE 0b** in `evidence/p13-1218/briefs/r453c-round2-wide-route.md` — the wrapper-OFF state on phi4-mini twice in one session, one arm with the route's own opt-out variable set and one without, same wheel, five steady reps each, per-arm stream digests. Pre-registered branch with a threshold that sits between the effect under test and the instrument's own repeat spread: a rate change inside the untreated arm's three-SE means the wide route is NOT the executed path, my correction is wrong, and the round is re-read at source before any code is written; a slowdown of the order the code's own comment documents for that route means the route executes and the brief's target stands. Cost: 2 processes, about 2 minutes on the card, and it is the cheapest thing in this lane that can invalidate an 11-minute build.
