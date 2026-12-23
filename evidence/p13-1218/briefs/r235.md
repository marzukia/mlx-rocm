# ORDER R235 - pin the gated face: phi4-mini paired at 21 repetitions, with the first-arm pollution removed

SOURCE=RULING 4346. R234 confirmed the win on llama31-8b (-8.859 ms, 17.3 standard errors) and mistral-7b (-8.014 ms, 14.7) and reproduced the neutral face (gemma-4-e4b, -0.265 ms, 1.0), but the gated face landed at -8.553 ms and only 4.05 standard errors - under my 5-sem confirmation bar - with one outlier repetition in each arm. The drift bracket also fired read (c): the three phi4 control medians spread 60.3 per cent because the FIRST arm of the session ran sick (247.311 ms, range 147.2-599.9), while the paired control (155.413) and the final control (153.648) agreed within 1.1 per cent.

PURPOSE: one face, pinned. Determine the gated face's true paired saving with the session's first arm sacrificed, and check whether the smaller delta in R234 was pollution or a real session dependence.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d and control wheel 637ff91e27b1ed966bec41335bd6e674, both reused, NO REBUILD. Prefill only, instrument OFF, default pin, decode FROZEN.

DESIGN - four arms on phi4-mini, one process per arm, in this order:
1. WARM-UP arm on the control wheel, 3 steady repetitions, DISCARDED from every statistic but printed and stamped as discarded. Its purpose is to absorb the first-arm effect, not to be measured.
2. CONTROL arm, 21 steady repetitions (22 with the cold repetition excluded).
3. CANDIDATE arm, 21 steady repetitions.
4. FINAL CONTROL arm, 21 steady repetitions - the drift check, printed separately, never averaged with arm 2.
Alternate nothing this round: the order above is fixed, because the position term is what I am measuring.

MANDATORY GUARDS (R234 proved they earn their keep):
- PER-ARM BOUND 90 s; the session aborts at the first failed arm and reports.
- DEVICE-SCOPED OCCUPANT CHECK, refined this ruling: the stop fires ONLY for a process whose memory is attributed to our target card (card0 / GPU[0]) or when free bytes on the target card fall below 12,000,000,000. A process on the other card is REPORTED but does NOT stop the session - my R234 stop condition was device-blind and killed a healthy session that way, and that is now corrected.
- POST-FAULT DUMP: any fault prints the device snapshot plus the arm's last three repetition walls.
- Print EVERY per-repetition wall for every arm (the full list), plus each arm's own start and end stamps, median, spread, median absolute deviation, memory records, identity verdict and logits digest with its banked-reproduction flag, wheel md5, prompt sha, and the token count actually processed.
- NO-WORK DRY RUN first, printing the four resolved command lines, the wheels' md5, the resolved model path and the target-card free-memory reading.
- One result file per arm with its own digest; bank MANIFEST and MD5SUMS; session START/DONE and the executed arm order printed as each arm begins.

COMPARE AND PRINT WITHOUT JUDGING: the control median (arm 2) beside the candidate median (arm 3) beside the final control median (arm 4), with the delta in milliseconds and per cent, both control arms' agreement percentage, and each control/banked-wall ratio against the 12-22 bank (evidence/p13-1218/r231-board/banked-board.json). NO anchor percentage and NO percentage against the 80 per cent line in your terminal. Denominator label: GRADED_BOARD_PREFILL_PAIRED_R235.

PRICE: four arms at the measured unit rate (about 6.7 s per 9-repetition arm, so about 16 s for a 21-repetition arm) = expected 40-55 s of card including the warm-up and the dry run. HARD STOP 3 minutes. ONE correction round, then stop and report. Print actual elapsed per arm; count any failed attempt as machine time spent.

READS I WILL RULE, pre-registered before any number lands: (a) delta at 5 standard errors or more AND the two control arms agreeing within 5 per cent - the gated face's saving is CONFIRMED, and I take the size to the operator with both ruler readings and the qwen35 score-move caveat; (b) delta under 3 standard errors - the effect is not resolvable at 21 repetitions, the face goes to the operator as real-in-sign-only, and no further phi4 round runs without his word; (c) the two control arms disagree by more than 5 per cent - the harness cannot resolve this face, and campaign effort moves to the two confirmed faces; (d) any fault, or an occupant on OUR card - stop, report, route to me, do not re-run through it.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no accuracy-trade build, no decode leg, no new candidate, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
