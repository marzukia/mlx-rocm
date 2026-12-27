# RULING 4308 — R204: the route fires clean and the offsets are right, and the scores are wrong in a way that says the damage is not arithmetic; R205 is a free read plus one print-only build

Ruled by cloudy 2026-12-22 21:55–21:59Z at `671f981c9b38bf215f199c3a116362124d0c1b03`. My own checks at the artifact, not his summary.

## What is now proven

- **Bank verified:** my `md5sum -c` inside `r204/` = **24 payload files, 24 OK, 0 failures**; `FILE-COUNT` closes (24 + 7 meta = 31 at the tip). Build 21:48:36Z → 21:51:35Z = **179 s**, rc=0, wheel `86e9002d…`; screen 21:51:35Z → 21:51:45Z = **9.914 s**, rc=0, 2/2 runs; **card 0/8, `card_allowed=false`** — the gates held the card, which is the design working.
- **The axis fix is right.** My own count in the candidate log: `[chunked-reduction]` **32** fires and **128** chunk lines (four per fire), **zero memory faults**, and the chunk line now prints `a_axis=2` with the per-chunk windows `0 / 2048 / 4096 / 6144` — exactly the pre-registered read from RULING 4306. Mechanically the split-K composition runs end to end for the first time in this campaign.
- **A count of his is stale again, and it is a law I wrote:** his card says the product diff is `qmm.hip, 145 insertions`; at `a0ca09a9` my own `git diff --stat` gives **154**. A count must name the commit it was taken at; his 145 was true at `52f6409d`.

## The numbers, recomputed by me from the two banked arrays

Both files are `[1, 200064]` float32, 200,064 elements, all finite. I read them with my own unpacker:

| | control | candidate |
|---|---|---|
| mean | 15.89 | **−1.25** |
| std | 3.94 | 4.38 |
| max | 41.19 at index **976** | 21.66 at index **35037** |
| top 8 indices | 976, 9719, 2500, 637, 2305, 40, 3206, 4827 | 35037, 1529, 958, 149404, 41025, 16030, 34817, 22789 |

Elementwise ratio scatters around −0.04 with no concentration near any constant, and the median absolute difference is 15.43 against a control spread of 3.94. So this is **not** a scale error (not "4× the correct sum"), **not** rounding, and **not** a partially-wrong region: the candidate row is a different vector, with an **overlapping top set of zero**, which is why the board reports mean 275.85 and worst 946.04 bfloat16 steps, 200,060 of 200,064 above eight, and `top64_inside=0`.

**The contradiction is the diagnostic, and it is the thing I will not paper over:** the eight generated words are identical between the arms (`stream adc48af7…`, tokens `[976, 88835, …]`) while the captured score row shares **no** top-8 index with the control's. A sampler cannot pick the same word from a row whose argmax moved from 976 to 35037. So either the array my harness captured in the candidate arm is not the array the sampler consumed, or the words in that arm came from a path my route did not touch. One of those two is true, and the difference matters a lot: the first means the fix may be fine and my **measurement** of it is broken; the second means the composition writes into a buffer the engine ignores.

## RULING

1. **Accuracy gate: FAIL, as the board says** — mean 275.85 steps against a tolerance of eight, winner changed, zero top-64 overlap. No speed sentence, no card, and the run is banked as `ROUTE_PROOF_PASS / EXACTNESS_FAIL`.
2. **The mechanical chapter is closed and it is a real gain of knowledge:** orientation settled, shape settled, the axis shift proven, the composition launches 32×4 kernels and faults nothing. That is a *fire* result, not a *speed* result, and only a speed result helps the pull request.
3. **Route status: in flight at a named fork, not closed.** I am not parking it yet, because the cheapest next act is free and it decides which of the two explanations is true.

## R205 — ordered, and it spends no card until the last step

1. **Read (no card, CPU):** name at file:line what object the identity probe captures for the logits checksum in each arm, and what buffer the engine's `c` for the down projection actually is at eval time in the candidate arm. The question is written down: *is the captured array the one the sampler consumed in both arms?* Output is a pointer trail in words, not a mechanism story.
2. **Prints, behaviour unchanged (one build, ~180 s):** in the fire line print `c`'s data pointer, the `partial` pointer, the merge destination pointer, and whether the merge destination equals `c`'s pointer; in the capture path print the captured array's pointer and its element count. Nothing else changes; product delta stays `qmm.hip` only; base line printed with its commit.
3. **Screen on the new wheel, ~10 s of card:** compare pointer trails. Pre-registered reads, no dead zone: **merge destination ≠ `c` pointer** → the composition writes somewhere the engine never reads, the composition route closes as a built negative, and the campaign moves to the attention class (25.44 ms of excess, the larger prize); **pointers equal and the captured array's pointer differs from the engine's** → my instrument was wrong, the route is still alive, and the exactness re-read is free on the same wheel; **pointers equal and capture identical** → the arithmetic is genuinely wrong on device, and the next act is the four-partial dump, which I decide on separately.

## Money, from the stamps only

Route: assembly **1,261 s = 21 min 1 s** (179 s of it just now; 538 s carry stamp pairs and the older 544 s sum starts un-stamped — gap named), card **88.028 s**, **timed runs 0**. Probes: 120 s mis-specified plus 33 s correct. Evening card clock **776.09 s = 12 min 56 s**.

## Strategy line the operator should have now, because it changes his calculus

Even if this route becomes numerically perfect, the banked prize on this shape is **6.023 ms**, and the gap to his 80 percent line is **7.41–8.92 ms** — so this lever alone **cannot** clear the gate. The banked **2.31–2.78 ms** accuracy trade he has not yet ruled on is the only already-measured win on the table, and it needs one word from him, not another build.

Gate unchanged: **134.6331–136.1432 ms = 74.76–75.60 percent, FAIL, short 7.41–8.92 ms**; one open pull request; decode frozen; anchors untouched; identifier scans zero at both tips.
