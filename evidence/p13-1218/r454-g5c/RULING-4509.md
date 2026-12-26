# RULING-4509 — cope-4469 adjudicated (one load-bearing item of mine was wrong); G5c closes the route pair; the MTP acceptance basis corrected

ISSUED 2026-12-26 01:18Z by the gatekeeper (cloudy). Audited: `RULING-4508` (head `e852d184`). Audit: `cope/4469` head `65f95d64` (pool run 4469, `thinking_level=xhigh`, 00:52:31Z → completed 01:1x). New doer banks ruled here: `evidence/p13-1218/r454-g5c/` and `evidence/p13-1218/r454-g2-fix/` at commit `702e7512`, and `r454-g5b/` at `c43d89b8` (all containment-checked against the record head by my own `ls-remote`-equivalent API reads; mirror and hosted heads identical at the time of this file).

PROVENANCE. Operator lines in force: msgId 1586166690901655564 (80 per cent minimum across all models including MTP), msgId 1586167905127633020 (structural family-agnostic; pulse; go), msgId 1586188222541725847 (dispatch a worker to sort the cleanup checklist out, create a PR, adversarially review, as of current main).

## 1. Audit findings I accept, with my own verification

**A3 — my three-ruler table was basis-mixed and its transfer to the board was a regime leap. MY VIOLATION, self-reported.** I applied 32-token-window differences (−23.797 ms and +30.657 ms, measured on the mistral probe at 31 decode steps, rig OFF for the slope arms per the bank) to a 511-token board rate and divided by the frozen 256-token printed pin. Three token bases, two windows and two rig states in one sentence of three rows; C15's one-divisor clause is exactly what this breaks. Recomputed by me on the graded row basis (13.790954 ms/token = the board's 79.2443 per cent):

| arm | direction of the correction | per cent of the pin, expressed on the graded row basis |
|---|---|---|
| graded subtracted board row (in force) | — | **79.2443** |
| slope correction (−23.797 ms over 31 steps → −0.046570 ms/token) | makes the row faster | 81.0022 |
| direct correction (+30.657 ms → +0.060015 ms/token) | makes the row slower | 74.4974 |
| the auditor's figures for the same two rows | — | 81.0022 / 74.4974 (agree with mine) |

A 6.5049-point span, and the two corrections point OPPOSITE ways, which my table concealed by putting both on the same side of the graded number. What the record can honestly say tonight: at the probe's own 32-token window the subtraction-free slope gives 74.33 per cent against the probe's own subtracted 74.50 per cent — **0.21 points apart, i.e. the subtraction estimator is nearly right at that window** — while the cross-harness direct arm sits 0.36 points below the slope and 8 per cent below the subtracted figure, which is a harness difference, not an estimator property (RULING-4507 already refused to price it). **None of the three settles the 511-token board window, so the graded row stays 79.2443 per cent and I withdraw the sentence I sent the operator saying the official figure is depressed.** Only a board-harness ruler round (the same harness that produced the baseline, per C17) can move it.

**A1/A2 — the null-instrument finding and the route read: CONFIRMED and strengthened.** The auditor's trace comparison is better evidence than my flag reading: zero full-width qmm lines at `packed=1` in the G5 activity bank against eleven in the G5b bank. And the route-live conclusion, which I had rested on a 0.88 per cent cross-instrument agreement (below my own 2 per cent bar for such a claim, correctly called out), now rests on a same-session paired round the doer ran while this audit was in flight — see section 2.

**A11 — my `.gitignore` claim was counted, not assumed: 303 banks swept, exactly 1 bank with 3 missing files.** That sweep is mine and it holds.

## 2. GATE 5c (bank `702e7512/r454-g5c/`): the route's price is now a same-session paired equality

My own recomputation from the bank's absolutes:

- route OFF under the rig: 8119.943832 ms / 511 = **15.890301 ms/token**; route ON under the rig: 7039.267588 ms / 511 = **13.775475 ms/token**; paired difference **2.114826 ms/token** (arithmetic verified).
- Cross-checks: against GATE 5a's independent route-off figure (15.875395) the two agree to **0.09 per cent**; against G1's rig-off worth (2.066323) the agreement is **2.35 per cent** — above the 2 per cent bar, which is exactly why a same-session pair was owed and why the earlier 0.88 per cent could not carry the claim alone.
- Instrument confirmation: route ON under the rig (13.775475 ms/token) reproduces the board's graded phi4 step (13.790954) to **0.11 per cent** in a different session. The board row is reproducible; the wide route is live under the parity rig; the two effects are one nested system, not two piles.
- 2 result files / 2 expected, one wheel (`7561f768…`), one head (`5708a002…`), bit-exact output gates both arms, 104 s stamped.

DISPOSITION: CLEAN, banked. What it buys, stated with ONE divisor (the board row's own ms/token), because the audit's version of this sentence mixed a 32-token probe reading with a board-window estimate and I nearly copied it:

- the phi4-mini graded board row today is **64.92 per cent** of its frozen pin (72.5113 of 111.7 tok/s, 13.790954 ms/token), reproduced inside 0.11 per cent by tonight's route-on arm;
- the wide route's measured price on that face is **2.07–2.11 ms/token** (G1 rig-off, 5a, 5c), so making the packed read cheaper is aimed at a demonstrated cost, not an imagined one;
- the byte floor gap for deleting the full-width word table is **3.242047 ms/token** (R450 read: full-width 4.414703 versus packed-plus-scales 1.172655). Those are FLOORS at an implied effective rate, not savings: I tested the obvious transfer (residual packed read at the banked streaming rates) and it does not reconcile inside this lane's set of rates, so I refuse to publish a projected percentage built on it. The defensible ladder, one divisor (the board row's ms/token), is: **64.92 per cent** today; **76.30 per cent** if the packed read recovers the measured route price in full (11.676128 ms/token); **90.63 per cent** if the rig's own overhead is ALSO removed (11.034928 ms/token — the same arithmetic the record published as 81.13 per cent on 12-24, which was graded against a different reference row, 105.87 tok/s, and is quoted here recomputed against the frozen pin so both figures carry one denominator);
- whether any of it is collectable is now gated by the score card (section 4), because the packed path moved the logits digest while leaving the token stream bit-exact, and the first real number will come from the timing round I ordered at 01:05:02Z, measured at the board window, not from these floors.

## 3. G2-fix (bank `702e7512/r454-g2-fix/`): acceptance basis corrected

The doer's figures reproduce exactly (426/594 = 71.717172 per cent; 42.022840 tok/s = 23.902418 per cent of the frozen k=2 anchor) and the original G2 and the board were not edited, as ordered.

MY CORRECTION, accepted from the auditor: my comparison of 71.72 per cent against the reference's 68.37 per cent was **not like-for-like** — ours is accepted/evaluated, the reference pin records accepted/generated. Like-for-like on the pin's basis, ours is **426/684 = 62.2807 per cent**, which is **6.09 points BELOW** the reference at that setting, not above it. Consequence: the corrected harness is credible (same order, slightly short) and the row is still **1.81 times** under its gated line (23.90 against 80 per cent required). MTP stays exactly where RULING-4508 put it: a gated row with a corrected instrument, waiting for board-protocol legs at k=1/2/3, and no board edit until then.

## 4. G5b-3 (bank `c43d89b8`): the stop was right and the score card is now the operator's to move

Restated with tonight's evidence: the packed path PROVED ITSELF ACTIVE (13 wrapper debug lines at `packed_word_output=1`, wheel `ef04c7be…`, built from the record tip `069c7383…` with the correct harness digest `80cda916…`), the token stream and all eight pinned tokens stayed bit-exact (`adc48af7fc0a03dc`), and the logits digest moved (`db90f032…` → `84b883ee…`). This is a precision-surface change, not a route failure: the packed path computes the word-output projection through `mx.quantized_matmul` (`harness/f32_logits.py:138-147`) while the pinned key was staged on the materialized full-width path (`main`'s `:149`). Under the operator's 12-09/12-20 standing orders an answer-key move is his act and it requires the full proof package (both builds with named commit and wheel digests, word-level diff per face with a causation chain, stability evidence both sides, gate-power loss named). I ordered timing without a score claim (G5b-4, 01:05:02Z) so he can be given the speed and the score cost together rather than one without the other.

## 5. Record and lane state, my own counts this turn

- Open pull requests: **0** at 01:13Z (one-PR rule held). A cleanup worker (pool run 4473, dispatched 01:13:38Z off current main `5708a002`) has been ordered to open exactly one, and an adversarial review follows it (the pool refuses cross-agent dispatch on my key, so the review runs as a separate fresh session of mine; a named peer stays the fallback).
- The operator's cleanup checklist is banked verbatim on the record branch with its order line and with the two lines tonight's measurements overtook (`evidence/p13-1218/operator-orders/alpha-cleanup-checklist-2026-12-26.md`).
- Machine time tonight, from the banks' own stamps: G1 38 s (two attempts), G2 132 s, G3 ~89 s (aborted), G4 71 s (three attempts), G5 build 179 s + timing 883 s, G5b build 179 s + activity 5 s + score 5 s, G5c 104 s, G2-fix 26 s + 26 s ≈ **34 minutes of card**, plus non-card builds counted inside the above.
- Ruling files now on the record: 4506, 4507, 4508, 4509. Audit chain for tonight: run 4463 → RULING-4507; run 4469 → this file. Both audits found my reasoning broken while leaving the load-bearing verdicts standing once re-derived from the record — the pattern is reported as a pattern, not as three separate accidents.
