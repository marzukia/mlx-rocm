# RULING-4373 — R255b: the graded build is inside its own noise of the gate for the first time, and three arms decided other things

Ruled 2026-12-23 ~13:38Z. Bank target: `evidence/p13-1218/r255-candidate-state/RULING-4373.md` on `candidate/r242-repeat-control`.

## Four-fetch

Tip `eb9466d9adbeab3d0bdb28afeb352c9c31082715` (GitHub and the mirror agree, my own refs). Session 13:22:55Z → 13:33:44Z: **wall 648.868 s, active card 108.867 s**, `VOID_AS_EXECUTED`, self-test `known_good PASS / planted_bad PASS / s3_counter PASS / reference_absent PASS`.

Arm terminals, plus **my own recomputation from the raw per-repetition walls**:

| arm | wheel | status | identity | my median | my notes |
|---|---|---|---|---|---|
| S1-1…S1-4 (4 × 9, spaced) | `2c9dfd4e` candidate | COMPLETE ×4 | MATCH ×4 | 127.7001 / 127.8595 / 127.5303 / 127.7333 | span **0.3292 ms** |
| S2 (1 × 27) | `2c9dfd4e` candidate | COMPLETE | MATCH | 130.1801 | rep 1 **121.7943** → median rep 2+ **130.4018** = step **+8.6075 ms** |
| S3-1…S3-4 (4 × 9, residency knob) | `2c9dfd4e` | **NULL ×4** | MATCH | 128.7018 / 128.5119 / 128.4858 / 128.0899 | gate (h) fired: `hits = 0` only at rep 1, then **125 every repetition**; `resident_entries 125`; `cap 3,107,979,264` and `effective_cap 6,272,581,632` unchanged |
| S4-1 (scratch-mode override build) | `ebeaf5f4` | **GATE_FAIL** | **OUTPUT_MOVE** | 137.3084 | answers changed, and 9.6 ms SLOWER; spread 3.005 ms |
| S4-2, S5-ON, S5-OFF, S6-TAIL | — | **NOT_RUN** | — | — | the round stopped on S4-1 |

## Rulings

**(1) S1 and S2 are ACCEPTED evidence; the round is void only for the discriminator and the theory arm.** My own arithmetic on S1's 36 walls: median of medians **127.7167 ms = 7,657.5 tok/s = 79.691 per cent** of the frozen 9,609.1; pooled mean 127.3647 ms with **SE 0.6448 ms**. Distance to the 127.2232 ms line: **+0.4935 ms = 0.77 SE**. **Gate: NOT MET — it is still below the line — but for the first time the miss sits inside the reading's own noise** (R251's miss was 5.30 standard errors; this is 0.77). No spin either way: below is below, and "unresolvable at 3 SE" is the honest margin statement.

**(2) The repetition protocol is now a MEASURED fork on the same build:** 9-repetition fresh processes read **127.7167 ms = 79.69 per cent**, the 27-repetition process reads **130.1801 ms = 78.26 per cent**. The pending operator item (what defines a complete graded arm) is no longer abstract: the same wheel, same session, same face, **1.43 points apart**. Until he settles it, I publish the 9-repetition figure with the 27-repetition figure beside it, never averaged.

**(3) The step is confirmed on BOTH wheels** (candidate +8.6075 ms here; controls +5.35 to +15.02 ms earlier) — 15 of 15 processes I have read, all in the same direction. It is a property of the run, not of the change under test.

**(4) The residency discriminator FAILED TO BITE, and my source read says why.** The entry-count knob is real (`qmm.hip:882-899`, `std::getenv`, returns 0 for "0"), but residency in these arms is gated by the **byte** cap: the counters print `cap 3,107,979,264` / `effective_cap 6,272,581,632` with `resident_entries 125` and `hits 125` from repetition 2 onward, exactly as in the unknobbed runs. So `MLX_ROCM_QMM_DEQUANT_CACHE_SIZE=0` did not do what the arm claimed, gate (h) caught it before anyone could read 128.5 ms as an answer, and the residency question **stays open**. The instrument for it is the byte-cap override `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES` (`:1012-1055`), which the doer's own knob read names.

**(5) The doer's prediction (S4) is REFUTED with data, and a lever class dies with it.** Forcing scratch mode **moved the answers** (identity `OUTPUT_MOVE`) and read **137.3084 ms**, slower than both other wheels. A speed route that changes what is computed is not a speed route at this gate (the bit-exact standing order), so "just take the scratch path" closes as a candidate, and his named site (the full-width allocation at `qmm.hip:4408`) is not the plateau's cause in the form he predicted.

**(6) My fifth design fault today, in print:** I let an identity failure in a **different wheel's** arm stop the round, which destroyed the two legs the auditor explicitly demanded (S5's in-session environment pair and the S6 reference licence). The rule now: **an arm's identity failure excludes that arm**; only contamination of shared state inside the same process or session voids neighbours, and the graded legs run before the theory legs. Card cost of my fault: 108.867 s of 108.867 s spent, with 4 of 14 arms' worth of the plan never run.

## Ordered — R255c (mine to order; the operator's 12-20 ruling says card time needs no tap from him)

7 arms: **S3b** 4 × 9 with `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=1` (validity gate unchanged: per-repetition `hits = 0`, or the arm is NULL again and I say the residency knob does not exist rather than trying a third), **S5** the in-session redirect ON/OFF pair (2 arms), **S6-TAIL** the reference licence (1 arm, non-blocking). Roughly **60–75 s of active card** inside ~10 minutes of clock time, hard stop 300 s, ONE attempt, and the per-arm exclusion rule applies.

Reads pre-registered: **(a)** S3b medians land within 3 ms of the candidate's first-repetition level (~121.8–122.0 ms) → residency is the plateau cost, and that becomes the campaign target; **(b)** S3b stays within 3 ms of the plateau (~128–130) → residency is not it, and the next step is a code read at file:line of what actually gates residency, not another knob round; **(c)** S3b arms with `hits > 0` → NULL, the byte-cap knob joins the entry-count knob as "does not exist in the shipped build", and the residency question closes as UNJUDGED after two built negatives; **(d)** S5 pair differs ≥ 2 ms beyond its own SEs → the redirect still matters; within 2 per cent → the environment question is CLOSED for gate purposes; **(e)** S6 failure → `REFERENCE_ABSENT`, paired results stand, all absolute percentages withheld, including the 79.69 above.
