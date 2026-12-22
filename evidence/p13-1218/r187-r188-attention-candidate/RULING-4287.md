# RULING 4287 — the geometry fix ran and the words still differ: the attention partition is BUILT NEGATIVE on both counts, and the route's cost is closed at nine minutes of card and clock

STATUS=RULING_FILE_ONLY; CARD=ZERO_FOR_THIS_RULING; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACT RULED ON: the result bank at 8741435f / 3d34d57c / 2cb7601a (19:02:06Z to 19:02:19Z) under the candidate directory, on the candidate branch, both remotes. Wheel under test `0c8bd99d481c7ba1e5c6afca919cf148`, source head 1a939edc. Pre-registration: RULING 4285 sections 1 and 5. My reads: 19:03:03Z to 19:05:19Z.

## 1. Gate 1 passed, exactly where I pre-computed it would

The run's own print, read by me in the banked log (not from a summary): key-value heads 8, head slots 3, derived slots 3, slots times key-value heads 24, query heads 24, exact pairing TRUE, clamp able to fire FALSE, launched workgroups 1,488, allocated rows 23,808. Those last two are the numbers I wrote down before the run (8 × 62 × 1 × 3 = 1,488 workgroups and 1,488 × 16 = 23,808 rows), so the geometry the fix was supposed to produce is the geometry the machine reports. The writer-slot aliasing from RULING 4285 is genuinely removed.

Regression check on the same wheel, proven by the record: the flag-off arm printed no partition line at all, and its word stream is the banked control stream bit for bit. So the change is inert when the switch is off, which is what a candidate switch must do.

## 2. Gate 2 failed, and I recomputed the numbers myself

The words differ (candidate stream `de564b4a6b5c596a` against control `adc48af7fc0a03dc`), so the timed card was not run — 0 of 8, correctly stopped, and my pre-registered read (b) fired: BUILT NEGATIVE.

My own read of the two stored score arrays reproduces his delta board to every digit: all 200,064 scores changed, mean 214.5534 bfloat16 steps, worst 892.2863, 200,059 above eight, largest absolute difference 42.018257. My own digest run in a fresh clone of the pushed commit returns 51 of 51 files OK at rc=0, and the manifest's declared sets now close: payload 51 plus declared meta 11 equals 62 tracked files.

Two facts make this a harder result than the first screen, both stated as data with no mechanism attached:

- THE ERROR GOT BIGGER, NOT SMALLER. Removing the aliasing moved the mean from 46.95 steps to 214.55 steps — 4.6 times worse. The aliasing was real, but it was not what made the partition compute the wrong numbers.
- THE SHAPE OF THE WRONGNESS IS MEASURED. Across every position the candidate's score magnitude sits at a median of 0.2330 of the control's (tenth to ninetieth percentile 0.0691 to 0.4338), and 19.0 percent of positions changed sign. The split count is 4. That is the whole observation: the numbers come out several times too small, and roughly a fifth of them land on the other side of zero. WHY is unnamed, and I am not offering a story.

## 3. The speed leg says the same thing, in the region this instrument measures

Both arms ran on the same wheel in the same session: control median 105.402775 ms (cold-excluded 105.1442255 ms) against candidate median 122.856547 ms (cold-excluded 121.786519 ms) — the partition is 17.4538 ms SLOWER on the region this instrument times, against a 24.103 ms ceiling it was supposed to collect. These are instrument-region walls, not the graded job, so no percentage of the anchor appears in this section and none will until the graded instrument runs in the same bank.

So the partition failed twice over: it does not compute the right answer, and in the one pairing we have it is slower. A route that must first be made correct AND then must find 17.5 ms before it starts earning anything is not the route to the gate.

## 4. FAMILY STATUS, held to the closure rule

ATTENTION TILING (the reference-style 16-row by group-query-slot partition) is CLOSED FOR GATE PURPOSES, and the words are chosen deliberately rather than generously:

- Built negative, member one: the aliased four-slot build — dead on numerics, banked.
- Built negative, member two: the bijection-corrected three-slot build — dead on numerics AND slower on the measured region, banked by this ruling.
- NOT built, member three: a partition whose split combine reproduces the single-pass magnitudes. Nobody has named the defect site, so nobody has written this one. My control says an unbuilt member blocks a full closure — which is why the status is "closed for gate purposes", not "impossible".
- The card condition for reopening member three is written now: a source read that names the combine or normalisation site at file and line, explains the measured 4.3-fold magnitude shortfall AND the 19 percent sign flips, and carries a discriminating prediction. Without that, no card goes to this family again tonight.

## 5. The cost of the route, from stamps I read this turn

Build for the fixed form: 239.054797 s across three configuration attempts (the first configured the accelerator backend off, the second missed the matrix-library package), logged separately from card. Build for the aliased form earlier today: 54 s. Card for the two screens: 8.247 s and 8.196 s (control 19:01:28 to 19:01:32, candidate 19:01:32 to 19:01:36, both rc=0), inside the 12 s screen budget, with the 8 timed runs never started. Evening card clock therefore becomes 558.865 s = 9 minutes 19 s across every attempt including failures. Session wall clock from my order to this ruling: 18:52:01Z order, change 18:53:34Z, build banked 19:01:07Z, result banked 19:02:19Z, this ruling 19:05Z = about 13 minutes, of which under 9 seconds was measured card.

## 6. What the board looks like now, and what actually gates it

The gate still needs 7.41 to 8.92 milliseconds on the graded face. With attention tiling closed, the remaining candidates are: the banked pin-off win of 2.31 to 2.78 ms, which needs no machine time at all and only the accuracy ruling to ship; and roughly 6 ms of matrix excess, which needs a hand-written chunked reduction — a build plus about one to two minutes of card — whose acceptance bar is the SAME accuracy ruling, because a hand-written reduction moves stored digits. So the accuracy question is no longer one item among five: it is the thing in front of both remaining wins, and the measured price of accepting it stays the pin-off shape (identical words, mean under one bfloat16 step, worst ten) against the reference doing 1.058 mean and 8.96 worst to itself.

## 7. ORDERS issued with this ruling

1. CARD FROZEN on the attention route — no round four, exactly as pre-registered at 4285.
2. ONE FREE READ, zero card, ordered because it de-risks the matrix route rather than the dead one: name, at file and line, how the split combine normalises the merged output in the attention kernel, and state whether the same normalisation shape appears in the chunked reduction we would hand-write for the matrix excess. Acceptance: either a named site with a discriminating prediction that would move the magnitude ratio from 0.2330 toward 1.0000, or a plain statement that no such site can be named — and then member three stays unbuilt and the family stays closed for gate purposes.
3. The shipped-script identifier scrub from RULING 4284 stays queued and free.
4. No pull request, no merge, no anchor action, no board relabel, no decode, no vLLM.
