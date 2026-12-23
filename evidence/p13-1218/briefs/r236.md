# ORDER R236 - fresh seven-face paired board under the corrected protocol

SOURCE=RULING 4347 (the gated face's saving confirmed at -10.770 ms, 18.8 standard errors; the warm-up protocol stabilised the ruler - two control arms agreeing to 0.047 per cent; read (a) fired). The board I keep comparing against (the 12-22 bank) sits in a session 7-17 per cent away from tonight's level on the same unchanged build, so tonight's absolutes are not comparable to it without a paired step.

PURPOSE: re-establish the seven-face prefill board on a STABLE ruler - both wheels in one session, a discarded warm-up arm, longer repetitions, and a closing control arm - so the lane has a clean baseline for the next candidate. Our side only: this order touches no reference number and needs no permission.

DENOMINATOR DISCIPLINE, stated so nobody reads this as a quiet change: the 12-22 bank stays the criterion in force for the 80 per cent line. This new board is banked as a PAIRED board (per-face candidate/control ratios plus both medians), not as a replacement percentage table. Moving the published percentage onto it is a grading change, and that is the operator's decision. Do not print or imply any anchor percentage from this run.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d and control wheel 637ff91e27b1ed966bec41335bd6e674. NO REBUILD. Prefill only, instrument OFF, default pin, decode FROZEN.

DESIGN - sixteen arms, one process per arm:
1. WARM-UP arm, control wheel, phi4-mini, 3 steady repetitions, DISCARDED from every statistic but printed and stamped as discarded.
2. All seven faces (phi4-mini, gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, mistral-7b, llama31-8b): a control arm and a candidate arm, 21 steady repetitions each (22 with the cold repetition excluded), alternating which wheel runs first per face exactly as in R232/R234.
3. CLOSING CONTROL arm, phi4-mini, 21 steady repetitions, printed separately and never averaged with the face's own control arm.

MANDATORY GUARDS:
- PER-ARM BOUND 90 s; the session aborts at the first failed arm and reports.
- DEVICE-SCOPED OCCUPANT CHECK: stop only for a process attributed to our target card, or target-card free bytes below 12,000,000,000. Other-card processes are reported, never a stop cause.
- POST-FAULT DUMP: any fault prints the device snapshot plus that arm's last three repetition walls.
- Print EVERY per-repetition wall for every arm, plus each arm's own start and end stamps, median, spread, median absolute deviation, the identity verdict with the logits digest and its banked-reproduction flag, wheel md5, prompt sha, and the token count actually processed. Session START/DONE and the executed arm order printed as each arm begins.
- NO-WORK DRY RUN first, printing all sixteen resolved command lines, the wheels' md5, the resolved model paths, and the target-card free-memory reading. The session does not start without that print.
- Steady-count rule: any face finishing with fewer than 15 steady repetitions is UNVERIFIED for that face, named as such, with its death list (mistral-7b and llama31-8b carry a memory-death history; record it, do not adjust for it).

COMPARE AND PRINT WITHOUT JUDGING, per face: control median, candidate median, delta in milliseconds and per cent, both spreads and median absolute deviations, the two control-arm agreement on phi4-mini, and per face the control/banked-wall ratio against the 12-22 bank (evidence/p13-1218/r231-board/banked-board.json). NO anchor percentage and NO percentage against the 80 per cent line in your terminal. Denominator label: GRADED_BOARD_PREFILL_PAIRED_R236. Bank the ratios as a paired table so the next candidate can be compared against a stable session.

PRICE: sixteen arms at the measured unit rate (about 9-12 s per 21-repetition arm on this face, plus loads) = expected 170-200 s of card. HARD STOP 6 minutes. ONE correction round, then stop and report. Print actual elapsed per arm and per attempt; count any failed attempt as machine time spent.

READS I WILL RULE, pre-registered before any number lands: (a) the closing control agrees with the per-face controls within 3 per cent AND no face shows a candidate/control ratio above 1.03 - the board is accepted as the lane's stable paired baseline and the six-face versus phi4 picture is restated on it; (b) any face shows a ratio above 1.03 - that face gets a named paired re-check before the board is accepted, and nothing is called a regression until it lands; (c) the closing control disagrees with the per-face controls by more than 3 per cent - the ruler is still unstable, board sentences freeze again, and campaign effort narrows to the two faces already confirmed; (d) three or more faces die on allocation - stop and report, no memory-limit change, no re-run; (e) an occupant on OUR card or free memory below the floor - stop, report, route to me.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no accuracy-trade build, no decode leg, no new candidate, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
