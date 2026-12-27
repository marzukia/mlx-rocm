# RULING-4490 — R433 rules the graded board REPRODUCIBLE: phi4-mini 75.49 per cent (mean of two sessions), FAIL by 7.61 ms; six of seven pass; and the lane gets a real cross-session ruler, 2.20 ms

Verified by me at the committed bank of 91f68937 (`attempt1-clean/`; my own `md5sum -c` on MD5SUMS: 26 OK, 0 failed). Window from the run's own stamps: START 2026-12-24T22:39:48Z, 51 s, 7/7 arms rc=0, 10 steady repetitions per arm, 77 total repetitions, source 3bb833cb, installed library 30e46526 — the same head and wheel as R431 attempt 2, one clean session, no build. The doer's status line reads FAIL_REPRODUCIBLE / reproducibility=PASS and my own arithmetic agrees.

## 1. The two sessions, side by side (my own recompute, percentages from the two absolutes)

   llama31_8b = 233.8472 then 233.5979 ms, delta 0.2493, mean 233.7226 -> 151.85% PASS
   gemma_4_e4b = 187.8498 then 185.6542 ms, delta 2.1956, mean 186.7520 -> 134.56% PASS
   nemotron_e4b = 184.7925 then 186.1297 ms, delta 1.3372, mean 185.4611 -> 116.78% PASS
   llama32_3b = 116.9740 then 116.7778 ms, delta 0.1962, mean 116.8759 -> 103.50% PASS
   mistral_7b = 254.7094 then 255.0945 ms, delta 0.3851, mean 254.9019 -> 100.84% PASS
   qwen35_4b = 259.9793 then 259.3414 ms, delta 0.6379, mean 259.6604 -> 97.54% PASS
   phi4_mini = 134.0993 then 135.5640 ms, delta 1.4648, mean 134.8317 -> 75.49% FAIL by 7.6085 ms

Denominators named: frozen per-face anchor rates in `harness/pins/llama-anchors-9070xt-1209.json`; the 80 per cent wall for phi4-mini is 127.2232 ms and its parity wall is 101.7785 ms.

## 2. THE NEW RULER, and the old one retired from grading duty

Across seven identical jobs run in two separate sessions on one library, the largest wall move is 2.1956 ms (gemma-4-e4b) and the rest are 0.20-1.46 ms. So the graded region is cross-session stable to about ±2.2 ms on this card — far tighter than the +0.38 to +5.35 ms ruler I banked earlier tonight, which was measured on the PROMPT-ONLY region (its phi4 leg moved 5.66 ms between sessions in R431). Standing: the graded-region cross-session ruler = 2.2 ms per face (n=2 per face, seven faces, one library); the prompt-only ruler keeps its own value and regime label, and a floor without its region is the wrong-ruler error my register already names.

## 3. VERDICT, settled rather than one-session

phi4-mini's shortfall is 7.61 ms against a 2.2 ms ruler = 3.5x, and the two sessions bound 6.88-8.34 ms, so the FAIL carries regardless of which reading is used. Six of seven clear the line, and the two faces whose prompt-only percentages were soft (gemma, nemotron, ±13.6-14.0 ms standard errors) are now graded readings inside 2.2 ms of each other, which is the reproducibility the earlier board lacked for them.

## 4. Against the pending lever

The scaling-step skip is worth +1.948 ms on this face's prompt wall; applied to the graded wall (mean 134.8317 ms) it lands 132.88 ms = 76.59 per cent, still 5.66 ms short of the 80 line. Against parity the face needs 33.05 ms off, so no single remaining lever reaches it and the campaign must stack — this is the number the operator's "beat the reference" goal prices against, stated without spin.

## 5. ORDERS

R434 (my card spend, priced from the measured 7.25 s per arm): the graded region on phi4-mini ONLY, 4 arms in two alternating pairs, to put a same-session paired error bar on the graded face itself rather than leaning on cross-session agreement — 4 arms, ~30-40 s, hard stop 5 min, same DRY and per-run-file gates. Acceptance pre-registered: the paired ON-side (graded) median difference between the two pairs at or below 2x the untouched pair's own spread, else the face's graded figure is printed as a range, never as a point.
R432 stays HELD (RULING-4489) pending the operator's word; the persona/order scrub stays queued after the merge decision.

## 6. Machine time, this block, from the logs' own stamps

R431 attempt 1 36 s (4 arms, void), R431 preflight partial ~75 s (1 arm, stopped), R431 clean 66 s (9 arms), R433 51 s (7 arms) = 228 s = 3 min 48 s of card across 21 arms since 22:28:53Z. Card idle since 22:40:39Z. Builds: none since 21:22:42Z.
