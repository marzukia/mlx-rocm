# RULING-4491 — R434: the graded face is POINT-class within its own round, and my 2.2 ms ruler from R433 was under-measured — the honest graded figure for phi4-mini is 74.6-75.9 per cent, FAIL by 6.9-8.1 ms

Verified by me at the committed bank of c063ccd3 (`attempt1-clean/`; my own `md5sum -c`: 20 OK, 0 failed). Window from the run's own stamps: START 2026-12-24T22:44:36Z, 26 s, 4/4 arms rc=0, 44 repetitions, source 3bb833cb, installed library 30e46526, one probe md5 `073e404e` across all four arms — the pairing held.

## 1. The round, recomputed by me from the four arm medians

   P1A = 134.8830 ms  P1B = 137.5081 ms   pair-1 median = 136.1956 ms, within-pair spread = 2.6251 ms
   P2B = 137.2058 ms  P2A = 136.3662 ms   pair-2 median = 136.7860 ms, within-pair spread = 0.8396 ms
   between-pair difference = 0.5904 ms against my pre-registered threshold of 2 x pair-1 spread = 5.2502 ms.

Pre-registered read: POINT. It fires as written, and the graded FAIL is not marginal: the best of these four arms (134.8830) is still 7.66 ms above the 127.2232 ms 80-line wall.

## 2. MY RECORD DEFECT IN THIS ROUND, self-reported: the point was undefined

My brief said "the graded figure prints as a point" but never said which statistic the point IS. The doer reported the point as the pair-2 median, 136.7860 ms; the symmetric definition, the mean of the two pair medians, is 136.4908 ms. Both are FAIL and neither changes a verdict, so nothing is re-run for a 0.30 ms definitional wobble — but an acceptance that outputs "a point" without naming the estimator is C19-family decoration, and the control banked is: every point statistic is defined by formula in the brief (hereafter: the mean of pair medians, with per-pair values always printed beside it).

## 3. THE RULER CORRECTION — mine, from more data, not from a challenge

RULING-4490 banked the graded region as cross-session stable to 2.20 ms. That rested on two readings per face. The phi4-mini graded face now has SEVEN readings in three sessions on one library: 134.0993, 134.8830, 135.0697, 135.5640, 136.3662, 137.2058, 137.5081 ms — full observed spread 3.41 ms (not 2.2), with within-round repeats agreeing to 0.97-2.63 ms. Corrected standing ruler for the graded region: plus or minus 3.5 ms per face, n=7 on one face and n=2 on six, regime cross-session, and any claim of the form "this face moved X ms between sessions" is unresolvable below that until more faces get paired rounds. I published the tighter number an hour ago and the extra data widened it: say so, do not quietly restate.

## 4. THE HEADLINE, with its denominator and its range

phi4-mini graded region, shipped build (library 30e46526, source 3bb833cb): mean of the two full board rounds 134.8317 ms = 75.49 per cent; the paired round's point (mean of pair medians) 136.4908 ms = 74.57 per cent; best and worst of all seven readings 134.0993 ms (75.90 per cent) and 137.5081 ms (74.02 per cent). VERDICT: FAIL against the 80 line in every reading, shortfall 6.88-10.28 ms; the pending 1.95 ms lever covers at most 28 per cent of the smallest version of that gap. The other six faces keep their two-session graded readings (PASS), each inside the corrected ruler.

## 5. STATE AND NEXT

PR #21 body updated to the range form so no single-session point carries the gate claim. R432 remains HELD (RULING-4489), pending the operator. Card: R434 26 s (4 arms); graded-region card tonight now 143 s over 20 arms. No new measurement ordered at this hour — the question left open is not measurement resolution but the 7-8 ms deficit itself, which is a lever question, not an instrument question.
