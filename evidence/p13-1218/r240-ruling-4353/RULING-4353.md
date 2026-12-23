# RULING 4353 — R240 ruled: READ (c) FIRED AS PRE-REGISTERED; the accuracy option's speed effect on the 16-bit faces is UNRESOLVED and the item is CLOSED, with no speed sentence — and my own extra read shows the session drift is state-dependent, which kills the pooling shortcut

BANK: candidate/r240-fp16-price at 82ff0b70132d4075c7ecc7a44b6ad22f17b87988 (on the R239 bank; protocol plus result commits).

## Four-fetch, run by me this turn at the source

1. FILES AND DIGESTS. My own fresh clone of the pushed commit: 42 files in the bank, my `md5sum -c MD5SUMS` = 35 OK / 0 FAILED / 0 missing.
2. DIFF. Product delta `git diff e3fe2621..82ff0b70 -- mlx/ python/` = EMPTY, verified by me. Same wheel 2c9dfd4e stamped in every arm; no build clock consumed.
3. CHECKS. My line-wrap detector on the bank: rc=0, zero lines, exit code read from the detector and not from a pipe. Identifier scan by me at the tip: personal path 0, personal identity 0, personal domain 0, tailnet 0, personal email 0; box-name family 6 files / 8 lines, all the known scrub-script split-literal class.
4. EXECUTION. Session 2026-12-23T07:06:43Z -> 07:07:36Z = **53.748508335091174 s**, one attempt, zero correction rounds, six arms all rc=0, steady n=21 on the five measured arms, no deaths, no failed arms, warm-up discarded, closing arm separate. **My price estimate (35-45 s) was low by about 20 per cent**; still inside the 180 s stop. Corrected unit price banked: on the 16-bit face a 21-repetition arm costs **8.5-9 s including model load**, not the 7 s I priced from the other face.
5. HYGIENE. Every arm's outlier column (the rule banked in 4350) reads **zero** — no repetition above twice its own median in any of the six arms, so this round's medians are clean of the 270-760 ms class that polluted R238.

## MY OWN RECOMPUTATION from the raw per-repetition walls

- Per-arm medians (steady n=21 each): pair-1a ON **241.8366** (sem 0.1780), pair-1b OFF **243.7107** (sem 0.2402), pair-2a OFF **245.0070** (sem 0.2342), pair-2b ON **246.2115** (sem 0.1343), closing ON **246.3718** (sem 0.1552).
- Pooled ON n=42 median **242.9393** (sem 0.4471); pooled OFF n=42 median **244.4832** (sem 0.1918).
- **Delta pin-off minus pin-on = +1.5439 ms = +0.6355 per cent, sem 0.4865, margin 3.173 SEM.**
- **Position term, my own arithmetic on the raw means: P = late 245.0065 minus early 242.0386 = +2.9679 ms** — his printed value exactly.
- Digests: both ON pair arms and the closing arm reproduce 61910038; both OFF arms produce 0cf157f2. State is certified in both directions and both positions.

## RULING

**Read (c) fires on both of its legs at once: the delta (1.5439 ms) is smaller than the measured position term (2.9679 ms), AND its margin (3.17 sem) is under my 5-sem bar. So the accuracy option's speed effect on the 16-bit face is UNRESOLVED, no speed sentence is permitted, and the item CLOSES permanently for card purposes.** I walk the branch I wrote before the run; there is no third round on this question.

## THE FINDING NEITHER TERMINAL PRINTED, mine, and it makes the close stronger

The session did not drift uniformly, so the alternating design did not cancel the drift the way pooling assumes:

- ON arms moved **+4.2685 ms** from the early to the late position (241.2375 mean early, 245.5061 late).
- OFF arms moved **+1.6673 ms** over the same stretch (242.8397 early, 244.5070 late).
- The **closing ON arm (246.3718) is the highest ON reading of the whole session**, above both pair ON arms, so the ramp had not flattened by arm six.

Two consequences, both banked:

1. **A discarded warm-up arm is necessary but NOT sufficient.** On this face the ramp persists across at least six arms even with the warm-up thrown away — reproduced in two independent sessions: R239 (242.196 -> 244.134 -> 245.058) and R240 (the same upward shape). The instrument law from 12-18 that floors are leg-specific AND regime-specific now has a face-specific companion: **session flatness is a per-face measurement and may never be generalised across faces.** On the bf16 face R238's closing control sat 0.331 per cent off its pooled median (flat enough); on the 16-bit face the same protocol leaves a 3-4 ms ramp. My phi4 accuracy price (1.6-2.1 ms) rests on the flat face and is not contaminated; any 16-bit delta is.
2. **The pooled-median shortcut is void on a ramping face.** When the drift differs by state, "alternate the arms and pool" does not cancel the position term — it averages two different ramps. Standing control: on a face whose measured within-session ramp exceeds the claimed effect, a state delta may only be quoted from arms that occupy the SAME position in the session, or it is refused.

## DIRECTION, stated with its limit so it cannot become a cope

Both 16-bit sessions point the same way — the option slower by +1.13 ms (R239) and +1.54 ms (R240) — but neither clears my bar and both sit under their own measured drift, so the honest word stays **unresolved, not "costs about 1.5 ms"**. Why it still matters to the operator's accuracy call, and this is a gate condition rather than a measurement: if he adopts the option for the two milliseconds on the gated face, then **before anything carrying that option is presented to him as merge-ready, the option's effect on every face must be measured, because a cost on six faces against a gain on one is a C3 regression question, not a rounding note.** I do not spend card on that now — the option is not in the pull request — and I do not park the requirement either: it is written where the next candidate will trip on it.

## Lane state

The 16-bit speed question is closed. The accuracy option's only graded, card-backed price remains 1.6-2.1 ms on the gated face, below my confirmation bar and closed for further spend (4350). The independent audit the operator ordered (4352) waits on his confirmation to the admin lane; I am not burning a third dispatch. PR #14 OPEN at ff7bb258, one pull request. Decode FROZEN. Anchors UNCHANGED. vLLM untouched. Evening card clock 2052.938 + 53.749 = **2106.687 s = 35 min 6.7 s across 49 runs**, four builds.
