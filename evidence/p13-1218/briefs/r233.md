# ORDER R233 - paired board replication in a second session, with drift bracketing on the gated face

SOURCE=RULING 4344 (the candidate is a real gain on the graded region: -15.345 ms phi4-mini, -10.030 mistral-7b, -8.691 llama31-8b, -5.732 llama32-3b, margins 7.1-18.8 standard errors; qwen35-4b -1.767 marginal; gemma-4-e4b and nemotron-e4b neutral; nothing regressed). R231's uniform slowdown is resolved as a session-level shift: the base wheel itself ran 7.3-14.9 per cent slower last session than the 12-22 bank, near-uniformly, and the cause of that shift is UNNAMED.

PURPOSE: confirm the four wins reproduce, and measure the session ruler instead of assuming it. No new code, no rebuild, no gate change.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d and control wheel 637ff91e27b1ed966bec41335bd6e674, exactly as R232. Prefill only, instrument OFF, default pin, decode FROZEN.

DESIGN:
1. Replicate R232: all seven faces (phi4-mini, gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, mistral-7b, llama31-8b), candidate and control in separate processes, 9 steady repetitions each (10 with the cold repetition excluded), alternating which wheel runs first per face exactly as in R232.
2. DRIFT BRACKETING on phi4-mini: run the CONTROL arm three times in the session - once before the candidate arm, once immediately after it, and once at the very end of the board - 9 steady repetitions each. Print the three control medians SEPARATELY, with their own spreads, never averaged and never reduced to one number.
3. Print, per arm: wheel md5, source head, prompt sha, the token count actually processed, the arm's own start and end wall-clock stamps, median, spread, and the ten per-repetition records (wall, stream sha, ids, cache peak, effective cap, evictions, non-cache active bytes, resident entries). Per session: START, DONE, and the executed arm order as each arm begins. One result file per arm with its own digest, plus bank MANIFEST and MD5SUMS.
4. Print, per face, the control/banked-wall ratio and the candidate/banked-wall ratio against the 12-22 bank (read from evidence/p13-1218/r231-board/banked-board.json), so the session offset is visible on the face-by-face line rather than only in aggregate.

TERMINAL FORMAT: per face - control median, candidate median, candidate-minus-control delta in milliseconds and per cent, both spreads, both steady n, death list, both logits digests with the banked-reproduction flags (the qwen35-4b check again: control must reproduce the banked digest or the whole comparison is void), both wheel md5s. Plus the three phi4-mini control medians and their spread. NO anchor percentage and NO percentage against the 80 per cent line in your terminal. Denominator label: GRADED_BOARD_PREFILL_PAIRED_SESSION2. No attention-class figure.

PRICE: sixteen arms at the measured unit cost from R232 (93.795 s for fourteen arms, about 6.7 s per arm) - expected 108-115 s of card. HARD STOP 8 minutes. ONE correction round, then stop and report. Print actual elapsed per phase and count any failed attempt as machine time spent.

STOP CONDITIONS: three or more faces die on allocation - stop and report, no memory-limit change; an incomplete arm gets no median and is named; a control arm whose identity gate cannot be evaluated voids that face's pair and is named, not skipped.

READS I WILL RULE, pre-registered before any number lands: (a) the four resolvable wins reproduce with the same sign and margins of at least 5 standard errors, and the two neutral faces stay inside 1.5 standard errors - the gain is CONFIRMED, and the pull-request decision goes to the operator with both ruler readings printed; (b) any win falls below 3 standard errors in this session - the effect is session-dependent and one further paired session is ordered before anything is claimed; (c) the spread across the three phi4-mini control medians exceeds 5 per cent - the board ruler is unstable within a session, board-level sentences FREEZE, and drift bracketing becomes a standing requirement in every future board; (d) any face regresses beyond 3 standard errors - C3 stop, named to the operator as a regression, no follow-up framing.

STANDING CONTROL BANKED IN RULING 4344, applies from now on: a graded board in this lane runs BOTH wheels in one session and prints the per-arm control/banked ratios. A candidate-only board is screening evidence and may never support a regression claim.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no accuracy-trade build, no decode leg, no new candidate, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
