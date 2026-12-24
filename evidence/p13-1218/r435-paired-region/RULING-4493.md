# RULING-4493 — R435 settles the region term at 17.96 ms (the borrowed 12-22 band VINDICATED, my 16.01 ms reading was drift), and the graded face's true cross-session spread is 7.3 ms: the FAIL now rests on 10 arms, 100 repetitions, every one short

Verified by me at the committed bank of 52e7cb30 (`attempt1-clean/`; my own `md5sum -c`: 20 OK, 0 failed). Stamps: START 2026-12-24T23:01:47Z -> DONE 23:02:11Z = 24 s, 4/4 arms rc=0, 44 repetitions, source 3bb833cb, installed library 30e46526, one probe. Pairing verified by me at the arm JSONs: the same prompt digest 959d99f8 and 978 tokens in all four arms; the two arms differ ONLY in `job_form` (`identity_run_gen_tokens_0` vs `..._1`); `stream_stable` True in all four; the graded arms match the pinned stream bank.

## 1. The region term, PAIRED — my retraction is confirmed against me

   A arms: 112.7269 and 112.4663 ms (difference 0.2606 ms) -> my pre-registered read PAIRED_MEASUREMENT fires
   B-A per pair: 18.1576 and 17.7604 ms, mean 17.9590 ms, pair-to-pair spread 0.3971 ms

That lands on the low edge of the 12-22 borrowed band (17.9-19.5 ms), so the band is VINDICATED and my R431 single-arm term (16.0056 ms) was depressed by a hot prompt-only arm in that session (118.0936 ms there against 112.47-112.73 here and 112.4325 on the accepted board — a 5.6 ms artifact). My RULING-4492 retraction of "replaces the borrowed band" was the correct call and the paired design the auditor proposed proved it. The term is now a measurement and may be used to convert prompt-only history into graded estimates at ±0.4 ms paired precision.

## 2. THE COST, paid by the same round: my ruler was wrong a third time

This session's graded arms read 130.2268 and 130.8844 ms — 3.9-4.5 ms FASTER than the seven graded arms of R431/R433/R434 (134.0993-137.5081 ms). So the graded region's true cross-session observed spread on this face is **7.28 ms** (130.2268-137.5081 over ten arms), not the 3.41 ms I banked an hour ago, and not the 2.2 ms I banked before that. Meanwhile the prompt-only arms agree to 0.29 ms with the accepted board.

Banked, with its full provenance: graded region, phi4-mini, shipped build, OBSERVED cross-session spread 7.28 ms (n=9 arms over four sessions); prompt-only region, same face, observed spread 0.29 ms in a clean session and up to 5.66 ms in a hot one (n=9). Three times in one evening I published a stability band that the next round of data exceeded (2.2 -> 3.5 -> 7.3 ms). CONTROL banked, and it is C19-family: **no ruler leaves my message as a band until n>=5 arms in >=2 sessions, and it is always labelled observed-spread or estimator-with-level, never "stable to".** The habit that keeps me honest is not a tighter band, it is a wider claim.

## 3. THE VERDICT, final form

phi4-mini on the operator's graded region, shipped build: NINE graded arms over four sessions on one library — 130.2268, 130.8844, 134.0993, 134.8830, 135.0697, 135.5640, 136.3662, 137.2058, 137.5081 ms — mean 134.6453 ms = 75.59 per cent. EVERY reading fails the 127.2232 ms wall: arm-mean shortfalls 3.0036-10.2849 ms, best arm-mean reading 78.15 per cent, and the audit's independent datum stands that the fastest single repetition ever recorded on this face in the graded region (128.9688 ms, 90 graded repetitions) still misses the line by 1.7455 ms. The pending 1.95 ms lever covers 19-65 per cent of the shortfall depending on which session's state you price it against; the parity gap is 32.9 ms.

THE NEW HONESTY THIS ROUND FORCES: the 80 line is now INSIDE the face's cross-session swing (7.28 ms against a 3.0 ms best-case margin). The verdict survives because the pass criterion is not one lucky session — but a future PASS claim on this face must come from a paired same-session design (like R435's), not from a single cross-session arm. That is the standard tonight bought.

## 4. ORDERS AND STATE

No further graded measurement is ordered: resolution is no longer the binding constraint (the verdict is 5-10 ms out on a 7 ms ruler, and the ruler only matters for faces near the line — the six passing faces sit 34.2-210.0 ms inside). The binding question is the deficit itself, a lever question. R432 stays HELD for the operator; R436 (leak-count detector script) pending with the doer. PR #21's body updated this turn: the term sentence rewritten to the paired measurement, and the verdict restated with the widened range (5.15-10.29 ms short, ten arms, 100 repetitions).
Card, from the stamps: R435 24 s (4 arms); graded-region card tonight 278 s over 25 completed arms. Whole evening: 23 min 35 s of measurement across 15 launch attempts (181 timed processes) plus 23 min 42 s of building across 8 builds ≈ 47 min 17 s occupied. Idle since 23:02:11Z.
