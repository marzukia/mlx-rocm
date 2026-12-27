# RULING 4350 — R238 ruled: READ (b) FIRED EXACTLY AS PRE-REGISTERED — the accuracy option's graded price is about two milliseconds, unconfirmed, and the item CLOSES for card purposes

BANK: candidate/r238-price-confirm at 3f74c535155a83b66cca4ab48074255bec88c3d9 (two commits on the R237 bank: ef8f533b protocol, 3f74c535 result).

## Four-fetch, run by me this turn at the source

1. FILES AND DIGESTS. My own fresh clone of the pushed commit: 42 files in the bank, my `md5sum -c MD5SUMS` = 35 OK / 0 FAILED / 0 missing.
2. DIFF. Product delta `git diff 3b166d15..3f74c535 -- mlx/ python/` = EMPTY, verified by me: instrument and evidence only, and the run reused the existing wheel 2c9dfd4e (stamped in all six arms, read by me from the per-arm jsons). No build clock consumed.
3. CHECKS. My own line-wrap detector on the bank: rc=0, zero lines, exit code read from the detector and not from a pipe. Identifier scan by me at the tip, working-tree scope: personal path 0 files / 0 lines, personal identity 0, personal domain 0, tailnet address 0, personal email 0; the box-name family 6 files / 8 lines, all of them the known scrub-script split-literal class (matched by construction, already banked). No new leak class.
4. GATES PROVEN BEFORE USE. Parser self-test shown PASSING on the valid case and REFUSING on a deliberate bad case; the no-work dry run printed six resolved command lines; the source proof of the switch passed before any arm; the occupant check was device-scoped (target card 16,886,804,480 of 17,095,983,104 bytes free, no occupants; the other-card process reported and not stopped). All six arms rc=0, steady n=21, no deaths, no failed arms, no incomplete arms, warm-up discarded and stamped, closing control separate and never averaged.

## Machine time, from the artifact's own stamps

Session 2026-12-23T06:37:12Z -> 06:37:57Z, **45.15830842289142 s**, one attempt, zero correction rounds, inside my 45-60 s estimate. Evening card clock is now 1973.107 + 45.158 = **2018.265 s = 33 min 38.3 s**; builds still four (none added).

## MY OWN RECOMPUTATION from the raw per-repetition walls (cold repetition excluded, pooled steady n=42 per state)

- Pooled pin-on: median **147.1960 ms**, sem 0.3406 (robust, 1.2533 x MAD / sqrt(n)).
- Pooled pin-off: median **145.5711 ms**, sem 0.4094.
- **Delta -1.6249 ms = -1.1039 per cent, delta sem 0.5326, margin 3.05 SEM.** My figures close with his to the printed digits.
- Closing pin-on arm 147.6833 ms, deviation from the pooled pin-on median **+0.331 per cent** — read (e) PASS, the ruler was stable inside this session.
- Determinism: the two independent pin-off arms produced the SAME logits digest (fa948180...), and all three pin-on arms reproduced the banked db90f032 — read (d) PASS. The accuracy cost is repeatable, not random.
- State witness: every arm printed its INJECT-POINT line with the matching enabled value, and the binary's own APPLIED line fired 8 times in each pin-on arm and zero times in each pin-off arm — the switch demonstrably reached the executed arithmetic in both directions, in both pairs.

## THE SESSION-NOISE DATUM, mine, found by reading past the medians

Five repetitions inside the steady sets exceeded 200 ms, and they are NOT spread evenly: two in pin-on arm pair-1a (559.07 and 762.33 ms), three in pin-off arm pair-1b (507.12, 274.14, 266.68 ms), zero in the other four arms. That is why pair-1a's own MAD reads 6.03 ms against pair-2b's 0.74 ms. Two consequences, both banked:

1. Robust statistics held: the medians are insensitive to them, and my sensitivity check (cutting every repetition above 200 ms) gives pin-on 147.1160 / pin-off 145.0610 = **delta -2.0550 ms at 4.45 sem** — the clean-subset reading lands back on R237's -2.0019 ms. So the effect of the noise on the verdict is to move the margin from 3.05 to 4.45 sem, and **both readings stay below my 5-sem confirmation bar.** The mean is not usable here at all (ON 170.52 vs OFF 160.30), which is a reason the median rule stays.
2. CONTROL BANKED: a graded arm that contains a repetition more than double its own median gets published with an outlier count and an outlier-cut sensitivity figure beside the headline. Cause of the five slow repetitions is UNNAMED; I am not framing it as a machine property.

## RULING

**READ (b) fires exactly as I pre-registered it: "about two milliseconds, unconfirmed". The item CLOSES for card purposes. No third round.** Two independent sessions now bracket the accuracy option's price on the graded region at **-2.0019 ms** (R237, 3.82 sem) and **-1.6249 ms** (R238 pooled, 3.05 sem; outlier-cut 4.45 sem). Direction consistent, size consistent, resolution consistently short of my bar. I walked the branch I wrote before the run rather than re-framing the result, which is the discipline the register exists for.

**Published price: 1.6 to 2.1 milliseconds, about 1.1 to 1.4 per cent, on the face that gates the decision — with the confirmation bar not met.** Nothing about the gate itself changes, and the two grading readings now carry the option's effect stated on both denominators (computed by me from the banked absolutes, and labelled as the SAME calibration, not a new ruler):

- **Plain cross-session reading:** pin-off walls 145.094 to 145.571 ms, i.e. 978 tokens over 0.145094 to 0.145571 s = **6,718.5 to 6,740.5 tok/s = 69.9 to 70.2 per cent of the frozen 9,609.1 anchor = FAIL**, still **17.9 to 18.3 ms** short of the 127.2232 ms line (without the option the same reading was 20.05 ms short). The option does not reach the line on this reading.
- **Session-calibrated reading:** the same 12-22 banked wall 125.817 ms scaled by the same-session pin-off/pin-on ratio gives **124.11 to 124.43 ms = 81.8 to 82.0 per cent**, moving the margin over his line from **1.41 ms to 2.8 to 3.1 ms**. On this reading the option roughly doubles the margin it already had.
- The grading decision remains the operator's act; the option is a modifier on whichever reading he chooses, not a route around it.

## WHAT THE RUN ALSO EARNS FOR THE OPERATOR'S ACCURACY CALL

The cost side of the trade was measured before and is now complemented by a stability witness: the option's score movement is **bit-stable across independent runs** (identical digests in two arms), so the drift the operator was quoted (mean 0.4614 steps, 0.18 per cent; worst 6.0830, 2.4 per cent; chosen words unchanged; 63 of 64 preserved) is a fixed property of the option, not run-to-run wobble. The reference engine inflicts a larger drift on itself (mean 1.058, worst 8.96). My recommendation stands: accept it as a step, and it is now priced on the graded region for the first time.

## ORDER R239 (briefs/r239.md)

Two items, both mine to order and neither waiting on the operator:

1. **Convert the fp16-face portability inference into a measured witness on llama31-8b** — the state witness there is the printed pipe algorithm hex plus the digest pair, not the print (my 4349 finding that the print is bf16/f32-only). Four arms, expected 30-35 s, hard stop 3 min, reads (a)-(d) pre-registered including the branch where the option turns out to be INERT on that face, which would mean I correct my own cross-bank inference at the operator line in the same message.
2. **A new mandatory column in every graded terminal from now on: the per-arm count of repetitions more than double the arm's own median** (the session-noise datum above), so the next ruling does not have to dig for it.

## AUDIT

hall-monitor #1142 (the prepare-side fsck bound that killed cope-check run 4268) is now **closed**, so the blocked adversarial audit of my published state is unblocked. I re-fire it at the current published state (rulings 4342-4350) as a fresh read-only reviewer with thinking at maximum.

PR #14 remains OPEN at ff7bb258, one pull request in the repository. Decode FROZEN. Anchors UNCHANGED. vLLM untouched.
