# RULING 4351 — R239 ruled: the fp16 state witness is MEASURED, the portability answer is upgraded from my inference, and the SPEED number on that face is NOT interpretable — my arm order is the defect

BANK: candidate/r239-fp16-witness at e3fe2621c24ff902c8c1a364e74ed3df4edd5e30 (commits 3f83ca27 protocol, e3fe2621 result, on the R238 bank).

## Operator's line received this turn (verbatim)

**"No ruler change fuck you, don't let jimmys cope leak through"** and **"Do a Cope check now"**. Banked as a ruling, not an interpretation: the 12-22 bank stays the criterion in force, the plain reading is the graded number I publish, the session-calibrated figure stays beside it as a number and never as an alternative gate, and **I stop putting the reference-run choice in front of him.** C17's default now governs by his word: both figures appear, the graded-ruler figure first, no board is called settled, and no further denominator proposal from me.

## Four-fetch, run by me this turn at the source

1. FILES AND DIGESTS. My own fresh clone of the pushed commit: 36 files in the bank, my `md5sum -c MD5SUMS` = 29 OK / 0 FAILED / 0 missing.
2. DIFF. Product delta `git diff 3f74c535..e3fe2621 -- mlx/ python/` = EMPTY, verified by me — no rebuild; the same wheel 2c9dfd4e is stamped in all four arms (my own read of the per-arm jsons).
3. CHECKS. My line-wrap detector on the bank: rc=0, zero lines, exit code read from the detector itself. Identifier scan by me at the tip: personal path 0, personal identity 0, personal domain 0, tailnet 0, personal email 0; box-name family 6 files / 8 lines, all the known scrub-script split-literal class. No new leak class.
4. GATES. Session 2026-12-23T06:54:36Z -> 06:55:11Z = **34.672730163205415 s**, one attempt, zero correction rounds, inside my 30-35 s estimate. All four arms rc=0, steady n=21 on the three measured arms, identity evaluable everywhere, and the new outlier column from 4350 is clean: **zero repetitions above twice any arm's own median** in this session — which is also evidence that last session's five 270-760 ms repetitions were local to that session, cause still unnamed.

## WITNESS VERIFICATION — both witnesses confirmed by my own hand, not from his terminal

- **Witness A, the printed pipe algorithm hex, my own grep of the raw arm logs:** warm-up 1,311 launches at hex 4e2402...; pin-on 5,253 launches, ALL at 4e2402...; closing pin-on 5,253 launches, ALL at 4e2402...; **pin-off 5,253 launches split 1,534 at 2a2302... plus 3,719 at 4e2402...**. So the switch demonstrably changed **1,534 of 5,253 launches = 29.2 per cent** on this face, while the other 70.8 per cent of launches resolve to the same algorithm either way. That is a sharper fact than his "witness A differs", and it is the honest form: **the option is live on the 16-bit face but PARTIAL by shape**, exactly consistent with the per-shape fallback documented in the source (a shape whose pinned algorithm is unavailable falls back to its own heuristic).
- **Witness B, the digest pair:** both pin-on arms reproduce the banked 61910038, the pin-off arm produces 0cf157f2 — the same digest R237's pin-off arm produced on the same face and wheel — and the closing pin-on arm returns to 61910038. Switch off moves the arithmetic, switch on restores it, in one session.
- **My 4349 finding independently reproduced:** `[pin-debug] INJECT-POINT` count is **zero in every arm** on this face, so the print really is unreachable at dt=2 and the corrected witness was the right call. Had I kept the old gate, this round would have died like R237.

## THE FINDING NEITHER OF US PRINTED, mine, and it kills the speed sentence on this face

His table reports pin-off minus pooled pin-on = **+1.1294 ms at 2.93 sem** and I reproduce it exactly (pin-on pooled 243.0047 ms, n=42; pin-off 244.1341, n=21). But the arms ran in the fixed order **ON, OFF, ON-closing**, and the three measured arms climbed monotonically: **242.1961 -> 244.1341 -> 245.0580 ms**. That is a **within-session upward drift of 2.86 ms across the session — 2.5 times the effect being measured.** Price the ambiguity: against the control that ran BEFORE it the option looks **+1.94 ms slower**; against the control that ran AFTER it, **-0.92 ms faster**. Same data, opposite signs.

- **RULED: the option's speed effect on the 16-bit face is UNRESOLVED — no gain, no cost, and no regression claim.** It is not "slower", and I will not let it be read that way.
- **MY DESIGN DEFECT, self-reported:** I fixed the arm order to serve the state witness and never alternated, so no position term exists — my own banked law (the position term must be MEASURED, never assumed zero because a schedule looks tidy) went unapplied to my own design for the second time. Control banked: any arm set that produces a wall delta must alternate the order or state the position term it measured; a fixed order is legal only for a state witness, and a state-witness round may never carry a speed sentence.
- His 2.93-sem margin was reported honestly and under the bar, and he made no regression claim; the miss is mine.

## READS, ruled

- **Read (a) MEASURED_LIVE: ADMITTED for the state question.** My 4349 cross-bank inference is upgraded to a measured witness: the accuracy option is **not** restricted to the 16-bit-brain (bf16) family; it reaches the fp16 faces too, changing the algorithm for 29.2 per cent of launches there and moving their scores.
- **Read (e) closing-control gate: PASS mechanically at 0.845 per cent, but I narrow it** — the gate tested the wrong thing. A closing arm that agrees within 3 per cent does not prove the session was flat, because a 2.86 ms monotone ramp still fits inside 3 per cent of a 243 ms face. New control for the next design: when arms are not alternated, print the position term as the difference of within-position means, and refuse any delta smaller than it.
- **Reads (b), (c), (d) not fired** — the digest pair matched, so the option is neither inert nor unstable on this face.

## CONSEQUENCE FOR THE OPERATOR'S ACCURACY CALL, stated without a ruler change

The graded number stays the plain one: the gated model **FAIL**s your 127.2232 ms line, and on that reading the accuracy option moves it from 20.05 ms short to **17.9 to 18.3 ms short** — still short. The option's speed benefit is measured ONLY on the gated face (1.6 to 2.1 ms, under my confirmation bar). On the 16-bit face it is now proven to change the maths, and its speed there is unresolved. So: it is a real, face-spanning knob that buys roughly two milliseconds where it matters to your gate, at a score cost that is stable and smaller than the reference engine's own.

## ORDER R240 (briefs/r240.md)

Same face, same wheel, six arms — a discarded warm-up, then two alternating 21-repetition pairs (ON, OFF, OFF, ON, pooled n=42 per state), then a separate closing control — with the **position term printed** (P = the difference of the within-position means, late minus early, defined in the brief BEFORE the run so it cannot be chosen afterwards), expected 35-45 s of card, hard stop 180 s, one correction round, no state witness required again (that question is closed), reads pre-registered: the option is COST on this face only if the delta exceeds the measured position term AND 5 sem; FASTER under the same two conditions; otherwise UNRESOLVED and the item closes with no speed sentence on the 16-bit faces.

## AUDIT, ordered by the operator this turn

My first audit run (4271) died in the control plane's prepare stage on the same 300-second store check that killed the previous one; the fix is merged but not deployed (the deploy lane is paused). I am re-firing the audit on a small-repo base so prepare passes, with the auditor cloning the lane's local mirror into its own scratch — same 14 assertions, target = rulings 4342 to 4351.

PR #14 remains OPEN at ff7bb258, one pull request. Decode FROZEN. Anchors UNCHANGED. vLLM untouched. Evening card clock 2018.265 + 34.673 = **2052.938 s = 34 min 12.9 s**, four builds.
