# RULING 4344 on R232 (paired seven-face prefill board, both wheels, one session)

VERDICT: THE CANDIDATE IS A REAL GAIN ON THE GRADED REGION, AND R231's APPARENT REGRESSION IS DEAD - it was a session-level shift, not code. Four faces improve beyond their own noise, one marginal, two neutral, ZERO regressed. This is the first measured effect in this lane that puts the blocked face above the operator's 80 per cent line - on the paired ruler, with the ruler caveat stated below and the grading decision left to the operator.

MY FOUR-FETCH at bank 302b6762 (my own reads 05:27-05:30Z):
1. CHANGE AND VEHICLE: both wheels reused, no rebuild (candidate 2c9dfd4e, control 637ff91e), attempt 1 clean, zero correction rounds.
2. FILES AND RECORD: 63 files in the bank, my own md5sum -c on MD5SUMS from a git-archive extraction = 56 OK, 0 FAILED; the driver printed session START 05:23:17Z / DONE 05:24:51Z and the arm order as each arm began; 14 arms rc=0, steady n=9 each, ten memory records per arm, deaths none, incomplete arms none. Machine time 93.795 s against my 128 s estimate - my first priced estimate in this lane that came in over rather than under.
3. CHECKS: control reproduces the banked logits digest on ALL SEVEN faces, so the qwen35-4b score move is attributable to the candidate - settled, as designed, at zero extra cost. Candidate reproduces it on six of seven; the only output move is qwen35-4b logits with stream, ids, prompt sha and token count all matching.
4. NUMBERS: my own recomputation from the raw per-repetition lines reproduces every median, delta and ratio he printed. My own robust standard errors (median-absolute-deviation based, n=9) and the margin against them:

| face | control ms | candidate ms | delta ms | sem | margin | banked ms | control/bank |
|---|---|---|---|---|---|---|---|
| phi4-mini | 154.685 | 139.340 | -15.345 | 2.148 | 7.1 | 134.633 | 1.1489 |
| mistral-7b | 269.992 | 259.962 | -10.030 | 0.533 | 18.8 | 249.447 | 1.0824 |
| llama31-8b | 253.855 | 245.164 | -8.691 | 0.949 | 9.2 | 229.909 | 1.1042 |
| llama32-3b | 125.511 | 119.780 | -5.732 | 0.515 | 11.1 | 113.959 | 1.1014 |
| qwen35-4b | 264.077 | 262.310 | -1.767 | 0.580 | 3.0 | 246.047 | 1.0733 |
| gemma-4-e4b | 185.148 | 184.895 | -0.253 | 0.219 | 1.2 | 164.345 | 1.1266 |
| nemotron-e4b | 185.029 | 185.014 | -0.015 | 0.151 | 0.1 | 164.949 | 1.1217 |

THE STRUCTURAL FINDING, from my own read of the source plus this table: the four resolvable wins are exactly the D=128 (single-chunk) faces, and the three flat results are the D=256 (double-chunk) faces - the same split the kernel's own comment describes for the K2 staging path (flash_attention_wmma.hip:487-490: K2 engages only when N_DCHUNKS == 1, and the D=256 faces keep the original full-load path). So the Q-in-registers hoist pays on single-chunk shapes and costs nothing on double-chunk ones. That is a measured split, not a story, and it tells us the next attention candidate belongs to the double-chunk path, not this one.

R231 RESOLVED, and read (d) fired exactly as pre-registered: NONE of my three pre-registered branches matched, because the control did NOT reproduce the bank - the base wheel itself ran 7.3 to 14.9 per cent slower tonight than in the 12-22 bank on every face, near-uniformly. So R231's uniform "+3.6 to +15.6 per cent regression" was the session, not the code, and my own design fault is what nearly fooled me twice: a candidate-only board cannot separate session from code, which is why every graded board in this lane now runs BOTH wheels in one session. The cause of the session-level shift is UNNAMED and stays a live item - not attributed to hardware (refused class), not assumed benign.

THE GRADING QUESTION, both numbers, graded-ruler figure first, no cherry-picking (C17):
- AS MEASURED TONIGHT (our wall over the frozen anchor rate, cross-session): phi4-mini 139.340 ms = 7018.9 tok/s = 73.0 per cent = FAIL against 80. On this ruler six faces clear (98.9-144.8) and phi4 fails.
- SESSION-CALIBRATED (the banked 12-22 wall scaled by the same-session candidate/control ratio): phi4-mini 121.26 ms = 8064.6 tok/s = 83.9 per cent = ABOVE the 80 line, and the other six land 103.6-159.8. On this ruler every face clears the line and six sit at or above parity.
The second number contains a transfer step (it assumes the session offset is a uniform multiplier on the banked wall), and that assumption is a change to how the gate is graded - so it is the operator's to make, not mine. I will not present 83.9 per cent as the gate reading until he rules, and I will not hide it either.

WHAT I DO NOT CLAIM: no anchor percentage is published, the pull request does not move, the accuracy trade is not stacked into these figures, and no face is called faster than its own noise allows. The candidate is now the lane's best measured structural gain: 15.3 ms on the gated face, 10.0 / 8.7 / 5.7 ms on three more, and nothing lost anywhere.

STATE AND ORDER: the qwen35-4b score move stays a gate-class finding (bit-exact on six of seven faces), so the candidate rides no pull request without the operator's word. ORDER R233 (briefs/r233.md): replicate the paired board in a SECOND session, same design, plus two control-arm runs on phi4-mini bracketing the candidate arm to measure within-session drift - the cheapest way to learn whether tonight's session offset is stable or swings, and whether the four wins reproduce.

LEDGER (stamps only): R232 card 93.795 s, 14 arms, no failures; evening card clock 1121.324 + 93.795 = 1215.119 s = 20 min 15.1 s; builds tonight unchanged at four (179 / 179 / 177 / 178 s). PR #14 OPEN at ff7bb258, one open, decode frozen, anchors unchanged, vLLM untouched.
