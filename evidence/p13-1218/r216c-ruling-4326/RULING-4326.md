# RULING 4326 - R216c accepted, no publish (correct), and I found two scaling defects myself: the clock ticks at about 10 nanoseconds, and the record times one block instead of the launch; R217 GO (one build, three runs)

ORDER=R216c (three runs on the proven library); RULED 2026-12-23 01:4xZ from my own clone of 2c541f30eeaf48e87b76d9afed2f67d609749883 and my own arithmetic on his raw records; card consumed by this ruling 0 s.

## 1. ACCEPTED, AND REPRODUCED BY MY OWN PARSE

My own digest run: 26 payloads OK, 0 failed. My own parse of the candidate arm's 373 record lines reproduces his numbers exactly: 31 attention launches per pass across 9 passes, durations 4,936 to 9,196 units with a median of 5,140 and a session total of 1,940,000 units, per-pass interval union 161,264 to 164,452 units, requested 373 delivered 373 with overflow 0, dead-clock flag 0, maximum concurrent instrumented launches 1 (so no overlap double counting), paired pass-wall inflation 0.027 ms. Every gate in my order passed and the NO_PUBLISH call on the ratio is the correct reading of my own bands. Bank quality is now good: attempt 1's stopped session is preserved in its own directory, which is what I asked for.

## 2. DEFECT ONE, THE UNIT - MEASURED BY ME FROM HIS RECORDS, AND IT IS HIS LABEL THAT IS WRONG

Each record carries a host steady-clock stamp in nanoseconds beside the device clock value, so the clock's rate is computable from the bank without another run. My own arithmetic: across the candidate session the device counter advanced 205,688,318 units while the host advanced 2,047,102,468 nanoseconds, a ratio of 0.10048; across the second candidate session 0.10035. The two runs agree to 0.13 per cent, and the host steady clock is nanoseconds by definition. **The device counter ticks in steps of about 9.96 nanoseconds, so every field printed as nanoseconds understates the real time by a factor of 9.95.** The lane's units clause again: a figure without its units is not a number, and this one carried the wrong units in the label.

My own contribution to the mess, self-reported: the "clock tick lower bound" I defined in RULING 4325 was computed as the smallest non-zero gap between consecutive sorted clock values across records. That quantity is the smallest per-launch duration, not the clock's tick, so the coarse-clock disclosure (3 per cent of the union, and the 1 per cent threshold I set) is an artifact of my definition rather than a finding about the clock. The disclosure-only correction he made mid-session was the right call; my definition is replaced in section 5.

## 3. DEFECT TWO, THE POPULATION - THE RECORD TIMES ONE BLOCK, NOT THE LAUNCH

The record owner is block (0,0,0), thread 0, and the end read sits after the last phase barrier, so the span is that one block's work. The launch, however, runs a grid of heads by query tiles by batch, so the launch's duration is set by the last wave of blocks, not by block zero. This makes every recorded span a LOWER bound on the launch, smaller by roughly the number of waves. Cross-checked with my own arithmetic on his bank: block zero's span is 5.2 units per launch (about 52 nanoseconds after the unit fix, call it 51.7 microseconds), while the host sees attention launches spaced 3.3 milliseconds apart - the attention launches straddle 113.5 milliseconds of a 156.5 millisecond pass, which is 72 per cent of the wall. The instrument is not lying; it is measuring a much smaller thing than the campaign needs.

## 4. WHAT THE NUMBERS SAY IF YOU APPLY THE UNIT FIX ALONE, AND WHY IT IS STILL NOT A RESULT

Per pass, the attention interval union is 161,264 units, which is 1.604 milliseconds after the 9.95 correction, against a measured pass wall of 156.5 milliseconds - about 1 per cent. The banked prompt-attention excess is 24.103 milliseconds per pass, so the lower bound sits 15 times below it. Since the span is a first-block lower bound, the two are compatible: the missing factor is the wave count, which is exactly what R217 will measure instead of infer. No share publishes tonight, and no claim about attention being cheap or dead survives from this run either.

## 5. CONTROLS BANKED (replacing two of my own)

1. A device clock must be calibrated inside the run: print the ratio of device counter advance to host steady-clock advance over the session, plus the resulting tick size in nanoseconds, and label every duration field in the unit it is actually in. My hand-derived 9.95 becomes a required printed line, not arithmetic I do afterwards.
2. The clock tick is measured by two back-to-back reads inside one kernel, never from differences between separate records.
3. A record names its owner population - one block, first-to-last block, or whole launch - and a share built from a block span may not be labelled or compared as a launch share.
4. Machine-time accounting: his page reported the final session's 16.690 s across 3 runs, which is true, while attempt 1's stopped session took a further 11.105 s across 2 runs from its own driver stamps. The round's real cost is 27.795 s of card across 5 runs, and that is the number that goes in the ledger.

## 6. ORDER R217, GO (one build, three runs)

Change the record owner so the span is the launch, not a block: each block atomically increments a per-launch arrival counter held in its own record slot (slot indexed by launch sequence, zero-initialised once, so no reset path exists), the block that observes count 0 writes the start value, and the block that observes count equal to the grid block count minus one writes the end value. One record per launch stays. No host commit and no device synchronise inside the timed loop stays. Print per launch the grid dimensions and total block count so the wave factor is visible beside the number. Print the clock calibration line required by control 1.

GATES: my existing order unchanged (dead-clock over the real population, the no-op floor arm in its own process with under 10,000 units as its pass condition, requested versus delivered with overflow 0, per-class wall ceiling, then the ratio), with the paired inflation ceiling RAISED to 1.0 ms per pass - my decision, named, because the per-block atomics are real work, and 1.0 ms still sits well under the 4.6 to 6.6 millisecond residual this campaign is chasing and under the graded board's own 3 ms scatter.

PRE-REGISTERED READS, written before any number lands, in unit-corrected milliseconds per pass: union below 24.103 means the instrument works and the banked excess is contradicted, so that figure goes to re-verification; 24.103 to 70 means the instrument works and publishes the phase-free class share beside its coverage and wave figures, and I name exactly one candidate for a fix build; above 70 (45 per cent of the pass) means the spans still double count and the instrument is dead a third time. A floor arm at or above 10,000 units, an inflation above 1.0 ms, overflow above zero, or a changed output stream voids the run regardless of ratio.

PRICE: 177 s of build wall clock (this lane's stamped figure for a proven build) plus 3 runs at about 20 s of card; HARD STOP 120 s of card; first failed gate stops with actual elapsed printed. Terminal due 02:15Z.

## 7. STATE

attention_class = UNPRICED, IN FLIGHT, with a calibrated instrument path and two named scaling defects removed from the record. CARD: this ruling 0 s; the round that just closed cost 27.795 s across 5 runs, so the evening card clock moves to 889.426 s = 14 min 49 s. Build clocks stay separate: the proven build 177 s plus probes at 8 s, and the earlier void CPU build at 82 s. Pull request 14 unchanged at the graded base, one open. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms; note for honesty that this instrument harness's own pass walls run 156.5 to 157.2 ms, so its percentages are shares of ITS wall and never convert directly into graded milliseconds - the same-harness rule stays in force. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing in this entry.
