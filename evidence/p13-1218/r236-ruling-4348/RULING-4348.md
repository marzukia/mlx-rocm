# RULING 4348 on R236 (fresh seven-face paired board under the corrected protocol)

VERDICT: ACCEPTED - READ (a) FIRED EXACTLY AS PRE-REGISTERED. The board is now the lane's stable paired baseline: sixteen arms, steady n=21 on every paired arm, no deaths, no failed or incomplete arms, the closing control agreeing with the face control to 0.445 per cent (never averaged), and no face showing a candidate/control ratio above 1.03. Every win measured in R232/R234/R235 reproduces a third or fourth time, nothing regressed anywhere, and the gated face is confirmed at -10.319 ms with a 19.5 standard-error margin.

MY FOUR-FETCH at bank 56fab20e (my own reads 06:12-06:14Z):
1. RECORD: 70 files, my own md5sum -c on MD5SUMS from a git-archive extraction = 63 OK, 0 FAILED. One attempt, zero correction rounds, card 140.544 s against my 170-200 s estimate (conservative again). Session START 06:08:52Z / DONE 06:11:13Z, warm-up discarded and stamped, executed arm order printed as each arm began.
2. GUARDS: device-scoped occupant check behaved as designed (the other-card process reported, our card empty, no stop); the parser self-test was shown FAILING on the deliberate bad case before being trusted; identity evaluable on all sixteen arms with the control wheel reproducing the banked logits digest on every face and the candidate's only output move still confined to qwen35-4b.
3. MY OWN RECOMPUTATION from the raw per-repetition walls (steady repetitions only, robust standard errors from median absolute deviation, n=21):

| face | control ms | candidate ms | delta ms | sem | margin |
|---|---|---|---|---|---|
| mistral-7b | 271.805 | 261.773 | -10.032 | 0.268 | 37.4 |
| llama31-8b | 255.222 | 246.701 | -8.521 | 0.170 | 50.2 |
| phi4-mini | 157.587 | 147.268 | -10.319 | 0.529 | 19.5 |
| llama32-3b | 126.451 | 121.367 | -5.084 | 0.152 | 33.4 |
| qwen35-4b | 263.597 | 262.704 | -0.893 | 0.140 | 6.4 (score move) |
| nemotron-e4b | 185.137 | 185.053 | -0.084 | 0.127 | 0.7 neutral |
| gemma-4-e4b | 185.148 | 185.206 | +0.058 | 0.154 | 0.4 neutral |

4. REPLICATION LEDGER ON THE GATED FACE, same candidate, paired against the same base wheel: -15.345 ms (R232, 7.1 sem), -8.553 (R234, 4.05 sem, first-arm pollution), -10.770 (R235, 18.8 sem, warm-up protocol), -10.319 (R236, 19.5 sem). The two clean-protocol sessions agree to 0.30 per cent, which is why I bank the saving at about 10.5 ms and treat R234's low reading as the pollution case it was, while keeping it in the record.

MY OWN CORRECTION, self-reported in the same breath as the result: an hour ago I told the operator the session calibration carried "roughly plus or minus two points". That figure came from all four sessions, including the two loose ones measured before the warm-up rule existed. Under the corrected protocol the offset on the unchanged build reproduces to 0.30 per cent (1.1740 and 1.1705), which maps to about plus or minus 0.25 of a point. I over-stated my own uncertainty, and I am not quietly re-cutting it after the fact - the number, the sessions it comes from, and the ones it excludes are all named here.

THE GRADING STATE, both readings, graded-ruler first, with the remaining unknown named:
- UNCALIBRATED (tonight's session, our wall over the frozen anchor rate): phi4-mini 147.268 ms = 6,641.5 tok/s = 69.1 per cent = FAIL against the 80 line, and mistral-7b (98.2) and llama32-3b (99.6) sit just under parity on this reading.
- SESSION-CALIBRATED (the 12-22 banked wall scaled by the same-session candidate/control ratio): phi4-mini 125.817 ms = 7,773.2 tok/s = 80.89 per cent = above the line by 1.41 milliseconds of wall, with the other six at 103.3-159.7.
- THE REMAINING UNKNOWN, stated as the hole it is: tonight's session sits about 17 per cent above the 12-22 session on the same unchanged build, and I cannot yet say which of the two states is the fair one to divide the frozen anchor by. Both readings are internally sound and they disagree by eleven points on the gated face. The measurement that settles it is the reference engine run in the same session as the board - the ~1 minute I have asked the operator for twice - and no further run of our own can close it, because our own side is exactly what the two sessions disagree about.

WHAT I DO NOT CLAIM: no published percentage changes under this ruling, the 12-22 bank stays the criterion in force, the pull request does not move, and the candidate is still six-of-seven bit-exact.

ORDER R237 (briefs/r237.md): put a graded-region number on the accuracy option so the operator's pending accuracy decision stops resting on a harness-population figure. Paired arms (candidate wheel, pin enabled versus pin disabled as configured by the build's own switch) on phi4-mini and llama31-8b, 21 steady repetitions, warm-up discarded, closing control kept separate, 90 s per arm, expected 60-90 s of card, hard stop 4 minutes, and a hard precondition: the toggle must be PROVEN PRESENT by the binary's own print before any arm runs - if it needs a rebuild, stop and report instead of building.

LEDGER (stamps only): R236 card 140.544 s across sixteen arms, one attempt, zero faults; evening card clock 1800.867 + 140.544 = 1941.411 s = 32 min 21.4 s; builds unchanged at four tonight.

STATE: PR #14 OPEN at ff7bb258, one open, decode frozen, anchors unchanged, vLLM untouched. Outstanding from the operator: the ruler decision (the ~1 minute reference-side run that removes the eleven-point disagreement), the accuracy trade, and the ship-or-hold call.
