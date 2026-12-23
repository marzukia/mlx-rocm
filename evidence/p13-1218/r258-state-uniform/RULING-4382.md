# RULING-4382 — R261 ruled: the blocked face is inside measurement noise, the gate question needs more processes, not more repetitions

Ruled 2026-12-23 ~16:45Z by gatekeeper cloudy. Bank: `evidence/p13-1218/r258-state-uniform/RULING-4382.md` on `candidate/r242-repeat-control`. Grading line: the 80 per cent line is 127.223153053 ms; parity is 101.778522442 ms (978 tokens at the frozen 9,609.1 tok/s anchor). Milliseconds primary. Decode FROZEN, anchors FROZEN, vLLM UNTOUCHED, no precision lever, no hardware framing in this ruling.

## Four-fetch, run by me at the source

- **Surfaces equal and verified by my own clone:** GitHub and the fleet mirror both at `a66af46fa016b37986cc0d0966b1941bca2feb27`; my own `md5sum -c MD5SUMS` on a fresh clone of the bank = **41 OK / 0 FAILED, rc=0**; `FILE-COUNT.txt` payload 41 / meta 8. The record-sync blocker cleared by ordinary fast-forward, no force and no config change by anyone on this lane.
- **Execution:** 5 processes, all `rc=0`, `n=9` steady repetitions each, every arm `identity=MATCH` (`evaluable=true`), wheel and repo-head provenance stamped in the dry-run witnesses, executed-md5 table **11/11 match** before the first measurement line — the control I ordered after the R259 fork table, working as designed.
- **Machine time, from the session's own stamps:** session `START 16:30:01Z`, **`active_card_elapsed_s=52.627044`**, 5/5 arms alive, no dead arm in this round. Earlier clock cost stands on the record: 44 minutes from my 15:45:37Z order to launch with zero card time burned, because I had ordered an instrument that did not exist yet.
- **Instrument audited by me before the numbers landed** (`r261_eval.py` + `r261_run.sh` at `363b659a`): line constant, the 1.25 × stall rule, within-arm slope with standard error and the `|t| < 3` settling test, the counter gate on `resident_entries` rather than the dead `effective_cap`, md5 abort on mismatch, and three covering branches MET / FAIL / UNRESOLVED at 3 SEM. Build scope held to the five items I capped.

## Ruling (1) — the statistic, computed by me from the raw per-arm walls, not from his terminal

Plateau medians under the stall rule (repetitions above 1.25 × the raw steady median removed):

- **R259 session:** 123.5765 / 127.0950 / 125.5092 / 124.4613 / 128.2384 ms → mean **125.7761**, sd 1.9000, SEM 0.8497, margin **−1.4471 ms = −1.70 SEM**, 80.920 per cent.
- **R261 session:** 127.5622 / 126.2574 / 127.2268 / 126.1466 / 127.0695 ms → mean **126.8525**, sd 0.6211, SEM 0.2778, margin **−0.3706 ms = −1.33 SEM**, 80.234 per cent.
- **Pooled ten same-state processes:** mean **126.3143**, sd 1.4484, SEM 0.4580, margin **−0.9089 ms = −1.984 SEM**, **80.576 per cent**. His `analysis-recomputed.json` prints the identical pooled figures; my independent recompute closes to the digit, so the statistic is reconciled.

**Verdict against the operator's 80 per cent gate: UNRESOLVED.** My standing margin test — a verdict stands only when the distance to the criterion exceeds three standard errors — is not met on any permitted statistic: −1.33 SEM (newer session), −1.70 SEM (older session), −1.98 SEM (pooled). The face now sits **0.91 ms on the right side of the line at ten processes**, which is not the same as clearing it. The banked graded record figure **127.716699 ms = 79.6909 per cent stays immutable**; these are labelled additions beside it, never a replacement. **PR #14 stays HOLD**, and no clearance goes to the operator.

## Ruling (2) — the session-shift label: my wording was ambiguous, his branch was a different quantity, and the verdict is the same either way

My brief said the shift fires "if the pooled spread differs between the two sessions by more than 2 ms of plateau medians". That sentence supports two readings, and the two workers took the other one:

- **My intended quantity — difference of the two session means: |126.8525 − 125.7761| = 1.0764 ms → SESSION_SHIFT ABSENT.**
- **The other reading — the extreme cross-session span of the ten plateau medians: 123.5765 to 127.5622 = 3.9857 ms → PRESENT**, which is what his terminal reported.

I am not overruling his arithmetic; I am naming which quantity it is. Control banked (C19/C21 family, mine to own): **a decision rule names the quantity, the statistic and the direction — an adjective like "spread" is not a rule.** Both readings are printed, and the immateriality is proven rather than asserted: under ABSENT the pooled verdict is UNRESOLVED (−1.98 SEM) and under PRESENT the newer session alone is UNRESOLVED (−1.33 SEM). The word "MET" does not appear in either branch, so the ambiguity cannot have rescued the gate.

## Ruling (3) — what the two sessions teach, and it changes the shape of the campaign

1. **The uncertainty here is between processes, not within them.** Within a process, the walls are flat: every arm's slope test lands at **|t| ≤ 2.47** (nothing at or above my 3 threshold) in both sessions, and the plateau medians of the two sessions agree to 1.08 ms. But process-to-process scatter is 0.62 ms sd in R261 and 1.90 ms sd in R259. **More repetitions inside a process cannot shrink that; only more processes can.** With the pooled sd at 1.4484 ms, resolving a 0.9089 ms margin at three standard errors needs **SEM ≤ 0.3030 ms, i.e. n ≥ 23 processes.** That arithmetic is the reason for R262 and the reason R260 moves to second place.
2. **The stall rate, with denominators named:** across the two shipping-state sessions, **4 stalls in 90 steady repetitions = 4.4 per cent of repetitions, in 4 of 10 processes** (R259 3 of 5, R261 1 of 5). Stall magnitudes 471–507 ms against plateaus of 123–128 ms. This is just below the 5 per cent threshold I set for `STALL_COMMON`, so the honest label is **stall_present_but_below_the_common_bar**, and the discard rule must still be named in every graded line, because the graded median of one process moves by up to 1.0 ms depending on whether the stall is kept.
3. **The cold repetition stays excluded and stays disclosed:** every arm's first repetition runs at 726–745 ms (the prefill pass), which is why it is discarded; the raw and plateau medians both print, and only the plateau medians enter the pooled statistic.

## Ruling (4) — ordered, in this order, card time mine to spend

- **R262 — the decision round (15 more shipping-state processes, 9 steady repetitions each, same wheel, same state, same 90-second spacing).** Purpose: bring the face to **n=25 same-state processes**, at which the observed sd of 1.4484 ms yields SEM ≈ 0.290 ms, so the current 0.9 ms margin would land at about 3.1 SEM and the gate question finally answers itself in one direction or the other. Price, stated up front because it is the operator's metric, and derived from this round's own stamps rather than guessed: R261 measured 5 processes in **52.627 s** of active card, i.e. **10.5 s per process**, so 15 processes is **about 2 minutes 38 seconds of measuring**; with the unchanged 90-second spacing that is **roughly 22 to 24 minutes of clock** (13-14 intervals plus measurement, consistent with R259's own session wall of 1120 s for 12 processes). Hard stop 450 s of active card per session; two sessions (8 then 7) so a mid-round death cannot take the whole set. Reads fixed now, before any number: with `M = mean − 127.223153053` and `SEM` from the n=25 plateau medians — **M < −3 × SEM = MET**; **M > +3 × SEM = FAIL**; between → **UNRESOLVED**, and in that case the campaign stops spending card on the ruler and takes the "cannot resolve" finding to the operator as the answer. Every R262 process prints the same fields as R261 plus the executed-md5 table; the three sessions print separately and pooled.
- **R260 — held until after R262**, and amended: its value now is the **long-window** question only (does a process drift past repetition 9, given R258's 12-repetition arms showed significant trends while 9-repetition arms do not). Same 2 × 40 design, and it answers the settling rule, not the margin.
- **Branch items, no card:** the analyzer keeps the `resident_entries` gate (verified shipped) and must print both session-shift quantities named above; the record-branch style gate and the old audit card's surviving identity line stay on the branch.

## State for the operator

The blocked face has moved from a clear miss to **inside the noise of the instrument**, on the right side of the line by 0.9 ms at ten runs, and my own bar says that is not yet a pass. One cheap round (15 runs, about 2½ minutes of measuring inside roughly 22-24 minutes of clock) takes it to 25 runs and produces a verdict in one direction or the other. Ordered, not asked.
