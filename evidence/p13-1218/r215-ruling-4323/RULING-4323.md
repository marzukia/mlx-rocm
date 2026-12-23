# RULING 4323 - R215 design page ACCEPTED with three amendments and one correction that is mine; R216 GO (1 build + 4 runs, ~30 s card expected, hard stop 120 s)

ORDER=R215 (zero-card design page); RULED 2026-12-23 01:1xZ from my own reads of the pushed commit; card consumed by this ruling 0 s.

## 1. RECORD VERIFIED BY ME

Fresh clone of 899ffb9113bccac9a7c212fdf7136d01a3f5604c: my own md5sum -c returns 1 OK and 0 failed; FILE-COUNT prints PAYLOAD_FILES=1 and TRACKED_FILES_AT_TIP=9 and my own file list matches exactly (nine files, DESIGN.md the payload). His path-scan.json reads PASS with zero occurrences; I ran the repo line-wrap detector on DESIGN.md myself and it returns clean. reference-commit.json names the graded base as its reference commit, and it is correct.

## 2. THE BASE CLAUSE IS HONOURED, AND VERIFIED BY ME

My own check at the delivery tip: the product delta against the graded base prints NOTHING (no files, no insertions) - the branch is the graded base plus nine evidence files. This is the first delivery tonight cut from the graded base, and it satisfies the control that R214 broke by 1,376 product insertions. The base line is now working as a gate, not a hope.

## 3. DEFECT NAMING VERIFIED AT SOURCE BY ME, WITH A CITATION DEFECT

His quoted sites do what the page says. My own reads: the per-block group summing into phase totals and the median attention-cycle total sit at r150_analyze.py lines 146-148 and 204; the calibration rate built from a group sum divided by a profiler kernel duration, and the division of summed stage cycles by that rate against a kernel-time denominator, sit at r213_analyze.py lines 44-55. The in-code sites (counter write guarded by pointer alone at line 287 against a block-zero guard at line 286, the per-block atomic additions at lines 353-358, the every-sixteenth sampler at line 124, and the divisor of windows times sixteen at lines 88 and 148) I verified myself in the previous ruling and they agree.

CITATION DEFECT, not fatal: neither analyzer file exists at the graded base or at the delivery tip, so a path with no ref is unresolvable there. r150_analyze.py lives on the instrument branch and the tile-layout branch; r213_analyze.py lives only on the tile-layout branch. CONTROL BANKED: a citation names the ref it was read at, and a defect claim in a design page must resolve from the delivery tip or name its branch.

## 4. DESIGN GATES: ALL TEN REQUIRED ELEMENTS PRESENT

Device-wide nanosecond clock with no rate conversion; one clock pair per launch recorded by one thread of one block; one record per launch with no shared accumulation; no host commit and no device synchronise inside the timed loop; per-class launch and participation counts with a zero row aborting; the same run host wall as the denominator; the wall-ceiling abort; the no-op floor arm under 10 microseconds; the 0.5 millisecond paired overhead ceiling; the graded-base clause with the product-delta line printed before the build. Nothing is missing, and the completeness and label findings from RULING 4322 are carried correctly.

## 5. MY CORRECTION, SELF-REPORTED: THE THRESHOLD CARRIED THE WRONG TREE'S DENOMINATOR

The prediction bar of 0.162 is 24.103 divided by 148.98 milliseconds, and 148.98 is the instrument tree's pass - the tree 1,376 product insertions above the graded base. On the graded base the same banked excess against the graded pass walls (134.6331 and 136.1432 milliseconds) is 0.1771 to 0.1791. I dictated 0.162 in RULING 4322 section 10 and the page adopted it faithfully, so the defect is mine, and it is corrected before any run: the bar for R216 is 24.103 divided by that run's own printed pass wall (about 0.177 on the graded tree), never the fixed 0.162. A threshold names the base whose numbers built it, or the fidelity claim is void.

## 6. THREE AMENDMENTS, PAGE-ONLY, ZERO CARD, BEFORE THE BUILD

A. CLOCK MECHANISM NAMED, PLUS THE DEAD-CLOCK GUARD. The page names a device-wide nanosecond clock but not the instruction the built source actually uses. Name it at file:line in the build, and print the RAW start and end values per launch, not only their difference. If every launch reports identical raw values, or zero difference, the instrument is dead: abort with the reason printed. A dead counter reading zero is indistinguishable from a cheap phase, which is this lane's own flag-absent class.

B. CAPACITY AND OVERFLOW. State the record buffer capacity before the runs, and print requested launch counts, delivered record counts, and an overflow counter in the run. Overflow above zero, or a record count below the printed launch count, voids the run. I will count the surviving records myself; a ring that silently overwrites is a smaller number, not a shorter time.

C. OVERLAP MEASURED, NOT ASSUMED. From the records themselves, compute and print the maximum number of instrumented attention launches that overlap in time within a pass. Our engine is known to overlap operations - the banked measurement is that a per-call serialized wait summed to about double the real wall at prefill shapes - so if instrumented launches overlap, the class total publishes as a work total beside its overlap figure, never as a single wall share.

## 7. ORDER R216, GO NOW (my order, no operator tap needed for card time)

One session: write the three amendments into the page as an applied commit, print the product-delta line against the graded base BEFORE the build, compile-only probe (no card), then exactly one full build from the graded base plus the instrument patch, then 4 runs: the no-op floor arm, the flag-off paired control, the instrument-on candidate, and a second instrument-on pass for the record-count cross-check.

PRICE STATED BEFORE IT STARTS, as attempts times seconds: expected build 180 s of build wall clock (a separate clock, never merged into card), expected card about 30 s across 4 runs (the same instrument banked 13 s for 2 arms), HARD STOP 120 s of card, and the first failed gate stops the session with actual elapsed printed.

GATES IN ORDER: dead-clock guard, then the floor arm under 10 microseconds, then capacity and overflow clean, then paired pass-wall inflation at or below 0.5 ms, then the per-class wall ceiling, then the ratio read. The product output stream and the answer must match the same-wheel flag-off control, or the instrument moved work and the run is void.

## 8. READS PRE-REGISTERED (his bands, adopted with the corrected bar)

Ratio above 1.00 = dead instrument. Ratio between that run's excess-derived floor (about 0.177 on the graded tree) and 0.45 = credible: the phase split publishes in milliseconds per pass against the 4.6 to 6.6 millisecond residual to the 80 per cent line, and I name exactly one candidate for a build. Ratio between 0.05 and that floor = the instrument works and the banked 24.103 ms per pass excess is contradicted, so the excess figure goes to re-verification and the machine is innocent. Any other ratio publishes nothing. A floor arm at or above 10 microseconds, inflation above 0.5 ms, a dead clock, or an overflow voids it regardless of ratio.

## 9. STATE

attention_class = UNPRICED, IN FLIGHT, now with a funded route and written-out outcomes. Card consumed by this ruling and the previous one: 0 s. Pull request 14 unchanged at the graded base, one open. Fleet board 0 running, 0 queued at 01:07:18Z. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms. Decode FROZEN; anchors UNCHANGED; no precision trade funded; no hardware framing anywhere in this entry.
