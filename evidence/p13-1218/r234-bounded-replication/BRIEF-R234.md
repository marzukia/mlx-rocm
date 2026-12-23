# ORDER R234 - replication of the paired win, four faces, bounded per arm

SOURCE=RULING 4345 (R233 VOID as executed: one sick arm ate an 8 min 8 s session with no per-arm bound - my design miss, guards now mandatory). The gain being replicated is ruling 4344's: -15.345 ms phi4-mini, -10.030 mistral-7b, -8.691 llama31-8b, -5.732 llama32-3b, with gemma-4-e4b and nemotron-e4b neutral.

PURPOSE: reproduce the win in a SECOND session on the gated face and the two other large wins, keep one neutral face as a control, and measure within-session drift - at a blast radius that cannot cost another 8 minutes.

SCOPE (four faces, not seven): phi4-mini, mistral-7b, llama31-8b (the three largest wins) and gemma-4-e4b (the neutral control face). llama32-3b, nemotron-e4b and qwen35-4b are OUT of this order.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d and control wheel 637ff91e27b1ed966bec41335bd6e674, exactly as R232/R233. NO REBUILD. Prefill only, instrument OFF, default pin, decode FROZEN.

DESIGN - ten arms, one process per arm, 9 steady repetitions each (10 with the cold repetition excluded):
1. Each of the four faces: candidate arm and control arm, alternating which wheel runs first per face (face 1 candidate first, face 2 control first, and so on), the executed order printed as each arm begins.
2. DRIFT BRACKETING on phi4-mini: TWO extra control arms - one before the phi4 candidate arm and one at the very end of the session - printed as separate medians with their own spreads, never averaged and never merged.

MANDATORY GUARDS (these are the reason R233 died, do not treat them as optional):
- PER-ARM BOUND 90 s. An arm that exceeds it is killed, stamped, and named. The SESSION aborts at the SECOND failed arm - no third arm is started, the run reports and stops.
- PRE-ARM DEVICE CHECK, printed per arm before the work starts: device total bytes, free bytes, and the list of any other process holding the card (pid and its memory), with a floor: below 12,000,000,000 bytes free the arm does not start and the session stops with the occupant list. If a foreign occupant is named, that is a finding for me to route - do not re-run through it.
- POST-FAULT DUMP: if any arm fails or prints an HSA exception, immediately print the same device snapshot and the arm's last three repetition walls, so a stall is described by data rather than argued about.
- DRIVER PARSER FIX FIRST: the memory-record gate must read reps_data (not the printed R70-REP lines) per his DRIVER-DEFECT.md, and it must be SHOWN FAILING on a deliberate bad case (a valid complete arm with the field removed, expecting the refusal) before it is trusted to pass. Report both verdicts.
- NO-WORK DRY RUN before the session: print every resolved command line for all ten arms, the wheels' md5, the resolved model paths and the requested memory floor. The session does not start if that print is missing.

PER ARM PRINT: wheel md5, source head, prompt sha, token count actually processed, the arm's own start and end wall-clock stamps, median, spread, all per-repetition walls (the full list, not just the spread), the memory records, and the identity verdict with the logits digest plus its banked-reproduction flag. Per session: START, DONE, the executed arm order, and the device free-memory reading attached to each arm. One result file per arm with its own digest, plus bank MANIFEST and MD5SUMS.

COMPARE AND PRINT WITHOUT JUDGING: per face the control median, the candidate median, the delta in milliseconds and per cent, and both control/banked-wall ratios against the 12-22 bank (evidence/p13-1218/r231-board/banked-board.json). NO anchor percentage and NO percentage against the 80 per cent line in your terminal. Denominator label: GRADED_BOARD_PREFILL_PAIRED_R234.

PRICE: ten arms at the measured unit price of about 6.7 s = expected 67-75 s of card, plus the dry run. HARD STOP 4 minutes for the session. ONE correction round, then stop and report. Print actual elapsed per arm and per attempt, and count any failed attempt as machine time spent.

READS I WILL RULE, pre-registered before any number lands (carried over from R233 unchanged): (a) the three wins reproduce with the same sign at 5 or more standard errors and gemma-4-e4b stays inside 1.5 - the gain is CONFIRMED and the pull-request decision goes to the operator with both ruler readings; (b) any win drops under 3 standard errors - session-dependent, one more paired session ordered before anything is claimed; (c) the spread across the three phi4-mini control medians exceeds 5 per cent - the board ruler is unstable within a session, board-level sentences FREEZE and drift bracketing becomes a standing requirement; (d) any face regresses beyond 3 standard errors - C3 stop, named to the operator as a regression, no follow-up framing; (e) the pre-arm device check names a foreign occupant or free memory below the floor - stop, report the occupant, and route it, do not burn another session.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no accuracy-trade build, no decode leg, no new candidate, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
