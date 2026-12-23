# RULING 4332 - R219c: the score-tile fix is bit-exact and 11.92 ms per pass SLOWER, so it is a built negative; the failure mode was predicted before measurement by the zero-headroom warning; the two-gate separation worked; the campaign returns to the matrix-rate question with a new design constraint

ORDER=R219c (reconciliation screen, then the paired measurement); RULED 2026-12-23 02:4xZ from my own clone of 51c8dd87457f3fa58bd1266862d092834c252dc2 and my own arithmetic on every rep wall; card consumed by this ruling 0 s.

## 1. VERDICT

REGRESSION, and therefore a BUILT NEGATIVE for the fix as implemented. Bit-exactness passed: token stream adc48af7 and the logits checksum db90f032 are identical between the flag-off and flag-on arms, so the change preserves the arithmetic exactly. Speed failed: control median 154.911 ms against candidate median 166.831 ms, a paired saving of -11.9195 ms per pass, or -12.719 ms with the cold repetition excluded from both arms. The lane stopped before round 2 exactly as pre-registered (any negative stops the lane), no second round, no candidate speed claim, no graded percentage.

## 2. MY OWN ARITHMETIC ON THE REPS, BECAUSE THE SPREAD LOOKS ALARMING

Each arm ran five repetitions whose first repetition is cold (768.4 ms control, 777.6 ms candidate, which is what inflates the printed spread to 618 ms - a cold-start artifact, not run-to-run wobble). Steady control reps: 150.199, 151.474, 154.911, 159.402. Steady candidate reps: 158.806, 164.993, 166.831, 172.122. Three of the four candidate repetitions are slower than every control repetition, and the candidate's fastest steady rep (158.806) sits within 0.6 ms of the control's slowest (159.402). The separation is 5.6 to 12.7 ms, which straddles but mostly exceeds my banked cross-process scatter of 5.454 ms for this face, so the direction is solid while the exact size is a band, not a point: between roughly 5.6 and 12.7 ms per pass slower, median 11.9.

## 3. THE MECHANISM IS MEASURED, AND THE WARNING IS IN LAST TURN'S RULING

RULING 4330 section 4 stated, before any number existed, that the change consumes the per-workgroup local-memory budget and may pay for traffic savings with fewer workgroups in flight. The two layout prints prove the footprint moved exactly as predicted: flag off reports 32,768 bytes of local share per workgroup, flag on reports 49,152. The arithmetic consequence is immediate and requires no machine claim: two workgroups at 32,768 bytes fit inside a 65,536-byte budget, while two at 49,152 do not, so the fix halves the number of workgroups that can reside together. The attention class is 33.94 ms per pass by my figure of record, and 33.94 plus 11.92 is 45.86 ms, a 35 per cent slowdown of that class - consistent with halved co-residency. That is the named mechanism, evidenced by the binary's own prints, and it is a software resource limit of my change, not a machine attribute.

## 4. THE TWO-GATE SEPARATION DID ITS JOB IN FOUR SECONDS

The reconciliation screen on this wheel returned RECONCILED: logits checksum equals the stored db90f032, the stream equals the stored adc48af7, the run form is named as identity_run_gen_tokens_1, the pin is recorded as unset, and every library configuration field is printed by name. So the earlier mismatch was a job-form and configuration difference exactly as the register inference said, the answer-key gate is closed for this wheel, and no time was lost arguing about it. My driver-level control now holds in practice: the reconciliation gate runs first in the key's own form, and the candidate gate stays control-relative.

## 5. WHAT THIS CLOSES, AND WHAT IT DOES NOT

Closes, as built negatives on measurement: the score-tile staging lever in this shape (this ruling), and the chunked K=8192 route which died on correctness with every output slot moved. Both are attention-class items. My 8.51 ms traffic estimate is not refuted as arithmetic - the traffic is real - but it is refuted as a price for this fix: removing that traffic while doubling the local-memory footprint costs more than it saves. Lesson banked: traffic savings that consume on-chip memory must be priced against co-residency in the same breath, or they are half an estimate.

Does not close: the attention class itself, priced at 33.94 ms per pass and still the largest measured block in the reading leg. What closes is the attempt to buy it back with staging changes at this tile size.

NEW DESIGN CONSTRAINT, banked from measurement and binding on every future candidate in this kernel: per-workgroup local share must stay at or below 32,768 bytes, because 49,152 halves co-residency and costs about 12 ms per pass. Any candidate that needs more on-chip memory must name the residency cost in its own price, or it is rejected at my gate.

## 6. NEXT, AS PRE-REGISTERED: THE MATRIX-ROUTE FALLBACK, DATA FIRST

RULINGS 4329 and 4328 pre-registered that if the attention staging and phase routes fail to produce a candidate above the bar, the campaign returns to the matrix-rate question, which remains the largest priced item on the board: we run 45 to 55 TFLOP/s where the reference runs 77 to 87 for the same job on the same card - a rate comparison against the criterion, not a hardware framing - with the K=8192 excess banked at +6.023 ms per pass two independent ways.

ORDER R220, zero card, page due 03:15Z: a root read of the multiply path naming, at file:line, what the reference's kernel does that ours does not (tile shape, register blocking, wave occupancy, instruction class), each difference priced in milliseconds per pass against the 4.6 to 6.6 ms residual, each carrying ONE discriminating prediction, the two built negatives excluded by name, and the section 5 residency constraint stated in the page header. Nothing builds until I rule that page. If the page cannot price any difference at or above the residual, it says so plainly and the campaign's remaining route is the accuracy trade in section 7, which needs no machine time.

## 7. LEDGER AND STATE

Card for R219c from the driver's own stamps: 12.877 s total - the reconciliation screen 4.221 s, control 4.221 s, candidate 4.275 s, plus driver overhead - across 3 runs of 5 repetitions each. Evening card clock moves to 935.680 s = 15 min 36 s. Build clock unchanged this round (no rebuild).

Ship state: pull request 14 unchanged at the graded base, one open, still HOLD at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL, short 7.41 to 8.92 ms. The only measured gain in the lane remains the 2.31 to 2.78 ms accuracy trade at 76.3 to 76.9 per cent, which waits on the operator's tolerance call and costs no machine time to accept. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing in this entry.
