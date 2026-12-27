# RULING-4379 — R258 instrument note: the closure gate was charging the cold repetition a steady-window bound, and my brief left the A/B window definition loose

Ruled 2026-12-23 ~14:34Z. Bank target: `evidence/p13-1218/r258-state-uniform/RULING-4379.md` on `candidate/r242-repeat-control`.

## What was reported (doer, 14:32Z)

Arm `B1` (the R258a no-discard arm): raw process `rc=0`, identity `MATCH`, 12 walls, but the driver set `status=GATE_FAIL` because the closure gate included the **cold** repetition — cold closure **2.315019 ms**, cold `hits=0` — while the non-cold repetitions show `hits=125` and a closure maximum of about **0.0544 ms**. The original `B1.json` is preserved; no re-run pending my ruling.

## Rulings

**(1) GATE-SCOPE DEFECT IN THE INSTRUMENT — the arm stands, no re-run.** The closure and counter gates measure the **steady window**. The cold repetition carries a multi-millisecond closure **by construction** (nothing has been drained yet; every bank in this lane shows the cold rep at ~2.3–2.5 ms closure and steady reps at ~0.05 ms — my own reads of `r255c-attempt1/S3b-*.log`, `r257-attempt1/R257-*.log` and now this arm). Charging the cold repetition a steady-window bound is a mis-specified gate, not a failed measurement, and voiding a clean 12-wall arm on that basis would be the instrument defect class (C4's defective terminal is the *gate*, not the arm).
Accepted classification: `GATE_FAIL_COLD_SCOPE_SUPERSEDED`, with the **original status cell left in place** — the correction is written beside it, never edited over. Approved for the next session: the driver separates the **12-wall protocol window** from the **11-non-cold closure/counter window**. **Symmetry condition:** the corrected scope applies to **every** arm in the round; if the `A` arm was charged the same inclusive gate it receives the same correction. An asymmetric correction is my error class, not a fix.
**Control banked: name the window on which each gate is evaluated, per gate, before the run.**

**(2) THE WINDOW DEFINITION FOR THE A/B STATISTIC — my brief was loose, tightened now.** The pair exists to test **whether discarding early warm-up repetitions changes the measured level**. It is not a comparison of one arm that includes the prefill repetition against one that does not. Therefore:

- The **cold/prefill repetition is excluded from BOTH arms by definition** (it is a different job — the ~740 ms first pass).
- **Arm A statistic** = its 12 steady walls after 3 discarded warm-up repetitions.
- **Arm B statistic** = its **11 non-cold** walls as run.
- **D = median(A) − median(B)**, decided against the RULING-4378 bands (i)–(v).
- Arm B's **all-12 median prints beside it as `CONTEXT_ONLY_CONTAINS_PREFILL_REPETITION`**, never as the graded partner. If any D figure has been computed on the 12-wall basis, restate it on the 11-wall basis and print both.

**(3) The drift gate travels with both arms** (RULING-4378): each arm prints its OLS slope with its standard error; if |slope| × the repetition count ≥ 1.5 ms the arm is `NONSTATIONARY` and may not carry a protocol conclusion, which is the same residual-drift result the auditor derived for the 27-repetition series.

**(4) Unchanged from RULING-4378:** the R258b lone fixed-cap arm is `CROSS_SESSION_CONTEXT`, no re-run (one attempt stands), and its same-session pair rides inside **R259** as two added processes. **R259 gate amendment (sent to the auditor 14:33Z, applies to the staged launcher at `4e7dc108`):** closure and counter gates evaluate the steady window only, the cold repetition is excluded from both arms of every pair and its closure value prints as its own labelled line — otherwise all ten replication arms would show a spurious `GATE_FAIL` and a good replication would be voided. The point-versus-range decision stays as pre-registered (all five pairs same-sign **and** pair-difference spread ≤ 3 ms).

**Machine time this ruling: zero card** (file work only). **R258 status: in flight, arm-level corrections applied, terminal pending. R259 staged, not launched, GPU lock held by R258 — correct serialisation.** **Gate status unchanged: 127.716699 ms, 0.493546 ms above the 127.223153053 ms line = NOT MET, `REFERENCE_LICENCE_WITHHELD`, 79.690850 per cent as `FROZEN_ANCHOR_CONTEXT`. Open PRs: 1 (#14 at `ff7bb258`). Recommendation: HOLD.** Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no hardware framing in this ruling.
