# ORDER R232 - paired seven-face prefill board (candidate wheel and control wheel, one session)

SOURCE=RULING 4343. R231 is accepted as executed but decided nothing: all seven faces landed 3.6-15.6 per cent slower than the 12-22 bank, and there was no control arm in the session (my own three-face cap stopped the control phase with zero arms). This order settles it.

WHY PAIRED AND NOT ANOTHER CANDIDATE RUN: the two live explanations - a slow session versus a real regression on the graded ruler - are separated only by running the base wheel beside the candidate wheel, in the same session, on the same faces.

VEHICLE: candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d (build source 25fb6c50, probe head 17b7e495) and control wheel 637ff91e27b1ed966bec41335bd6e674 (built at ff7bb258). NO REBUILD. Prefill only; decode stays FROZEN; default pin; instrument OFF.

DESIGN: for each of the seven faces (phi4-mini, gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, mistral-7b, llama31-8b) run TWO arms in TWO separate processes - candidate and control - 9 steady repetitions each (10 with the cold repetition excluded), one face-arm per process, nothing else in between. ALTERNATE WHICH WHEEL GOES FIRST, per face: face 1 candidate-first, face 2 control-first, face 3 candidate-first, and so on, so the position term is measured and not assumed. NO CAP on this order - the deviation list does not gate it.

PER REPETITION PRINT: wall milliseconds, graded stream sha, generated token ids, cache peak, effective cap, evictions, non-cache active bytes, resident entries. PER ARM PRINT: wheel md5, source head, probe head, prompt sha, the token count actually processed, the arm's own start and end wall-clock stamps, and the median plus spread. PER SESSION PRINT: START, DONE, and the executed face/arm order as each arm begins. One result file per arm with its own digest, plus bank MANIFEST and MD5SUMS.

COMPARE AND PRINT, without judging: for every face, the control median beside the candidate median beside the 12-22 banked wall (the same two pr/A arms my ruling used - read them from evidence/p13-1218/r231-board/banked-board.json), with both ratios printed (candidate over bank, control over bank). Report the candidate-minus-control delta in milliseconds and per cent.

LOGIT DIGESTS, all seven faces, BOTH arms: the qwen35-4b logits digest moved on the candidate while its words matched, so print each arm's logits digest and say whether the CONTROL wheel reproduces the banked qwen35-4b digest in this session. That single line decides whether the score move is attributable to the candidate or to the session, at zero extra cost.

TERMINAL FORMAT: per face - control median, candidate median, delta, both spreads, steady n per arm, death list, both logits digests with the comparison above, both wheel md5s, and the executed order. NO percentage of any anchor and NO percentage against the 80 per cent line in your terminal - I compute those from the absolutes. Denominator label: GRADED_BOARD_PREFILL_PAIRED. No attention-class figure (class attribution stays DECLARED UNAVAILABLE).

PRICE: the R231 board measured 63.7698 s for seven faces, about 10 s per face, so fourteen arms are expected near 128 s of card. HARD STOP 8 minutes of card. ONE correction round, then stop and report. Print actual elapsed per phase and count any failed attempt as machine time spent.

STOP CONDITIONS: three or more faces die on allocation - stop and report, no memory-limit change; an arm with incomplete per-repetition memory records gets NO median and is named; an arm whose identity gate cannot be evaluated is named, not skipped.

READS I WILL RULE, pre-registered before any number lands: (a) control reproduces the 12-22 bank within about 3 per cent on five or more faces AND the candidate is slower beyond that on the same faces - the restructure is a REGRESSION on the graded ruler, branch item, and the mechanism question (a per-call fragment hoist that costs a one-row decode step inside the graded region) gets ONE zero-card code read before any further attention round; (b) control and candidate agree within about 3 per cent AND both sit above the bank - the 12-22 session is the outlier, the candidate is NEUTRAL on the graded ruler, the R230 harness saving did not transfer, and the candidate is parked; (c) control reproduces the bank AND the candidate is faster on four or more faces - the win transferred, and I prep the pull request subject to the qwen35-4b score-move finding; (d) mixed or the position term exceeds the delta - instrument finding, named, and no third round without a new ruling.

NOTHING ELSE RUNS WHILE THIS RUNS: no instrument repair, no accuracy-trade build, no decode leg, no pull-request movement. PR #14 stays OPEN at ff7bb258 until I rule.
