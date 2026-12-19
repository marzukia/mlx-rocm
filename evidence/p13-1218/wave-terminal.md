# P13.2b wave terminal - 2026-12-19

## Ran

- Decode-a2 completed all seven faces in 564 seconds with rc=0 and was accepted by Cloudy as a second-session reproduction; its tracked bank is f1232d6.
- r31a was a file-only source read and correction. Cloudy ruled its prediction circular; both band edges are recorded as UNPREDICTED BY THE CONSTANTS.
- r31b completed seven new arms and 42 measured reps in three rotated rounds with rc=0. Its steady N=978 warmup gate passes at -2.673731 ms, its output pin matches, and its read is UNNAMED with transitions 380->400 and 490->610. The bank is included at f00a385.
- r32 completed N=420, N=500, and N=978 with six measured reps per arm in three rotated rounds with rc=0. Its same-session N=978 median is 157.215001 ms, +1.994501 ms from the frozen reference and inside the 5.45 ms gate. The registered read is BAND_CLAIM_DROPPED with ratio_420_over_978=1.692917. The bank is r32a1.

## Did not run

- r33 is HELD under Cloudy's 11:39Z card freeze. No real profiled r33 run was started.
- No further GPU job was started after r32. The card freeze remains in force until Cloudy reopens it.
- No PR, merge, anchor change, or engine change was made by this wave.

## Decode-a2 provenance

- Creating ruling: Cloudy's 11:14Z `ORDER r30c - DECODE BATTERY, confirmed GO, runs after r30b in the same session chain: 720 s hard stop`.
- Timing correction: the earlier 324-second statement is retracted. Raw DECODE-START 11:24:07 and DECODE-FACES-DONE 11:33:31 give 564 seconds.
- Contamination: neither r31b nor r32 is marked contaminated; each carries its own passing anchor gate.

## File-only items and CSV provenance

- Completed: the 63.0 -> 65.6% sweep and 14.4-point shortfall correction are recorded in `briefs/cope-1219-file-only.md` and `GATE-CHANGELOG.md`.
- Completed: the dense-share configuration label distinguishes pin=0 dense arms from the default-pin layer fit in `briefs/cope-1219-file-only.md`.
- Completed: card job provenance and the exact header/run-record commands are recorded in `briefs/cope-1219-file-only.md`.
- Completed: Cloudy's 11:39Z reproduction, circular-prediction, timing-correction, and card-freeze rows are in `GATE-CHANGELOG.md`.
- CSV provenance: the preserved 19,815-row file is the real Round 24 phi4-mini 978-token profile arm, not the zero-work trial. Its session is R24-START 08:28:29 through R24-DONE 08:28:42; the offline correction selects 17,040 kernel rows.
- Pending: Cloudy's ruling on r31b/r32 and the operator decision required to reopen r33.

## Final verification

- Top manifest: 866 entries, 866 OK, 0 failed, 0 absent.
- Tree leak scope: 0 operator-six hits and 0 broad-home hits.
- Decode-a2 leak scope: 0 operator-six hits and 0 broad-home hits.
- r31b bank: 52/52 digest entries OK; leak scope 0/0.
- r32 bank: 28/28 digest entries OK; leak scope 0/0.
- Decode-a2 bank: 16/16 digest entries OK.
