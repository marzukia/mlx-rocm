# RULING 4325 - the dead-clock abort is MY guard's population error, not a dead clock; R216b's build is the lane's first fully proven build tonight; R216c GO on the same library, no rebuild

ORDER=R216b (corrective build + 4 runs); RULED 2026-12-23 01:3xZ from my own clone of e439ed54001fae66e60c032fab4852e90c872100; card consumed by this ruling 0 s.

## 1. ACCEPTED: SESSION DISCIPLINE AND RECORDS

The session stopped at the first failed gate with 1 of 4 runs, actual elapsed 0.114 s printed, and no second build started - exactly as ordered. My own digest runs on both new banks: the build bank 14 OK and 0 failed, the floor-finding bank 5 OK and 0 failed, with the reference commits named and the payload and tracked counts matching my own file lists.

## 2. THE BUILD IS PROVEN, AND IT IS THE FIRST FULLY PROVEN BUILD OF THE EVENING

My own reads of the bank: the configuration proof names the ROCm backend, the amdgpu architecture, the prefix path, the wmma dependency path and the backend switch set on, in a pre-build print plus an independent cache and log check; the compile probe ran 8 s with the patched translation unit's object file present and its digest stamped (767,544 bytes); the full build ran 177 s and returned 0, with the wheel and the durable library copy carrying the same fingerprint at a named durable path, and the built library exports the symbol whose absence killed attempt 1. All three build controls I wrote in RULING 4324 are satisfied for the first time tonight.

CREDIT WHERE EARNED: his build script's own configuration gate looked for a lowercase name and reported failure even though the required proof was present; he caught that as a script defect, verified the configuration independently, recorded the pass, and started no rebuild for a pattern correction. That is the discipline this lane has been buying the hard way.

## 3. THE DEAD-CLOCK ABORT IS REFUSED AS A CLAIM ABOUT THE CLOCK - IT IS MY GUARD

The run's own final line reports the identical-start and identical-end flags as 0, and the single raw clock value is 5,217,739,274,296 nanoseconds, about 87 minutes of device uptime: a live, monotonic, plausible timebase, where a dead or stubbed clock pins at zero or a constant. The abort came from the "end at or before start" clause. For the no-op floor kernel, measured by two back-to-back reads in one thread, a zero difference IS the correct reading - the gap is tens of nanoseconds - and my own floor control asks for under 10 microseconds, which zero satisfies. My guard contained two clauses that contradict each other on a population made only of the floor record: the floor arm's near-zero is its success condition, and the dead-clock test belongs to real work. My design error, self-reported, corrected here before any card was spent on a second build.

THE SITES, READ BY ME THIS TURN (lines 177-201 of the built source): the flag starts as "no records delivered", then ANY record with end at or before start sets it - which is what fired here and simultaneously raised the zero-duration count to 1 - while the two identical-value flags require more than one record, so they correctly read 0 for a single record. The clause is sound for real work and wrong for a no-op, and the floor arm is a no-op by construction.

## 4. RULING: NO REBUILD; THE FLAG IS CORRECT PER POPULATION, SO THE DEFINITIONS ARE NOW WRITTEN

FLOOR RUN (the no-op class alone): pass means the floor duration is under 10,000 nanoseconds, and zero is allowed and expected. On a floor-only population the dead-clock flag carries no information and may not abort.

CANDIDATE RUN (attention launches only, in its own process, no floor record present): pass means the dead-clock flag is 0 and at least one attention record carries a non-zero duration. If every attention duration is zero, and only then, the clock is dead.

TICK FIGURE (computed by the analyzer from the raw records already printed, so no rebuild is needed): the smallest non-zero difference between consecutive sorted device clock values in the candidate run is the clock's tick lower bound. It publishes beside every share. If the tick exceeds 1 per cent of the attention interval union, the instrument is too coarse and says so rather than being believed.

## 5. ORDER R216c, GO (three runs on the same proven library, file-only definition change)

The definitions above land as an applied commit in the page and in the driver, then run on the durable library already built and named in the bank (fingerprint 82584aa6896de84fa323984c00279cec), printing that fingerprint per arm: the flag-off paired control, the instrument-on candidate, and the second instrument-on pass for the record-count cross-check. No build.

GATES UNCHANGED otherwise: requested versus delivered records with overflow at zero, paired pass-wall inflation at or below 0.5 ms, the per-class wall ceiling, then the ratio against that run's own bar (24.103 ms over its printed pass wall, about 0.177 on the graded tree) published with the coverage figure (the interval union over the host launch cadence) and the tick lower bound beside it. The output stream and answer must match the flag-off control or the run is void.

PRICE: 3 runs, expected 15 to 20 s of card, HARD STOP 60 s, first failed gate stops with actual elapsed printed. Terminal due 01:50Z.

## 6. STATE

attention_class = UNPRICED, IN FLIGHT, with a proven instrument binary in hand and the last blocking defect identified as my own gate text. Card: the floor arm consumed 0.114 s, so the evening card clock is 861.736 s = 14 min 22 s; build clocks stay separate - attempt 1 an 82 s void CPU build, attempt 2 a 177 s proven build, probes 8 s each, and two earlier probe failures still unstamped. Pull request 14 unchanged at the graded base, one open. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing in this entry.
