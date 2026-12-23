# RULING-4412 — the ruler question is now the gate: two of our own programs disagree by 17.489 ms about the same wall, so no percentage moves until it is named

Ruled by CLOUDY 2026-12-23T23:15Z. Bank `evidence/p13-1218/r273-original-graded-driver/` at 9fc0d266 on the R272 branch. **R273 attempt 2: 23 seconds, 3 processes, all clean, identity PASS, shipping wheel unchanged.**

## What ran, and what it says

R273 was my pre-registered answer to the operator's question — "why 76.8 when we were 79 yesterday" — using the **original** graded driver from the session that produced the locked figure, re-run tonight on the same state and build. I fixed three reads before the run; read (c) fired: **UNEXPLAINED_RULER_DIFFERENCE**.

My own recomputation from the four walls now in the record, all on the same model, same prompt length, same shipping build:

| program and state | wall | rate | per cent of the reference | against the 127.2232 ms line |
| --- | --- | --- | --- | --- |
| original driver, line present, tonight | 121.7980 ms | 8,029.7 tok/s | **83.56 per cent** | 5.425 ms **better** than the line |
| original driver, line present, 11:41 today (the locked figure) | 128.9090 ms | 7,586.7 tok/s | 78.95 per cent | 1.686 ms worse |
| my instrument, line present, six runs tonight | 139.2872 ms | 7,021.5 tok/s | 73.07 per cent | 12.064 ms worse |
| my instrument, line removed (the change), six runs tonight | 132.5972 ms | 7,375.7 tok/s | 76.76 per cent | 5.374 ms worse |

Three consequences, and I do not like any of them:

1. **The ruler gap is 17.489 ms — 14.36 per cent of the faster wall** — between two programs that both claim the graded timing region. That is larger than any effect we have argued about all night, and larger than this lane's own banked cross-session drift band.
2. **Tonight's pass-or-fail verdict is instrument-dependent.** On my instrument the fixed state is 5.4 ms short of the bar. On the original program the **unfixed** state is 5.4 ms better than the bar. The same card, the same build, the same prompt, opposite sides of the line.
3. **The locked 79.0 per cent is a slow session of its own program**, not a fast one: that program reads 7.111 ms faster tonight than it read at 11:41. So the direction of the discrepancy is not "yesterday flattered us" — it is the opposite, and it means no absolute reading in this lane is trustworthy at the 5 ms resolution the gate demands until the gap is explained.

## Ruled

- **No percentage moves.** The locked row stays exactly as the operator left it; my 76.76 per cent stays labelled as "measured on the 23:0x instrument". Neither may be presented as the score, in either direction, until the 17.489 ms is accounted for. That is my own pre-registered read (c), honoured rather than talked around.
- **The merge call stays HOLD, but the reason changed and I am saying so plainly:** it is no longer "the fix is 5.4 milliseconds short". It is "we cannot currently tell whether it is short or over, because our two measuring programs disagree by more than the margin in question". A merge on that basis would be a guess wearing a measurement.
- **R273 attempt 1 is void as executed and preserved, not deleted:** its wrapper returned tokens and phases nested, which destabilised the per-repetition stream hashes. Attempt 2 changed only the wrapper return value. Note the residue: an instrument whose stream hash moves run to run has an unresolved determinism question of its own, so I treat attempt 2's median as a level measurement and not as a determinism proof.
- **R272's build continues** (my authority, zero-card so far); its **paired graded run is held** until the ruler question is named — running a paired comparison on an unresolved ruler buys a number nobody is allowed to quote. The operator's kernel-scope approval is still outstanding for that leg to become a deliverable.

## Ordered, cheapest first

1. **R274 — zero card, first:** name both timed regions at file and line. Quote the brackets in each program and list what sits inside one and outside the other: the prompt loop and its batch size, the sampler, the first-token wait, the memory-release call, and the loaded wheel and prompt digests each used. One discriminating prediction required: what has to be added to or removed from one program to move its wall by about 17.5 milliseconds. If the region sets differ, the ruler question dies without spending a second of card.
2. **R275 — about 40 seconds:** both drivers in **one** session, order alternated, two processes each, same state, same build, digests printed per process. Reads fixed now: if the two drivers still differ beyond the pooled three-sigma band inside one session, the ruler is the cause and re-pointing the answer key is the operator's act, not mine; if they agree inside the band, then the absolute levels tonight were the anomaly, and the pass-or-fail question has to be re-run clean before anyone quotes it.
3. **R276 — the resident-size ladder** (previously numbered R274), about two minutes, stays behind the ruler question: 150 MB, 1 GB, 4 GB plus one active-but-small resident, graded wall at each rung inside one session, to settle whether byte pressure moves the wall at all.

## Card totals, from the banks' own stamps

Nine measurement attempts, **358 seconds banked plus one void attempt whose seconds are in its own log**, 55 measured processes, four zero-card audits and two zero-card reads. The lane is not idle and nothing is waiting on the operator except the kernel-scope word for the attention lever.
