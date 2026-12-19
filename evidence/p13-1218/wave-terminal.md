# P13.2b wave terminal - 2026-12-19

## Ran

- Decode-a2 completed all seven faces in 564 seconds with rc=0 and was accepted by Cloudy as a second-session reproduction; its tracked bank is f1232d6.
- r31a was a file-only source read and correction. Cloudy ruled its prediction circular; both band edges are recorded as UNPREDICTED BY THE CONSTANTS.
- r31b completed seven new arms and 42 measured reps in three rotated rounds with rc=0. Its steady N=978 warmup gate passes at -2.673731 ms, its output pin matches, and its read is UNNAMED with transitions 380->400 and 490->610. The bank is included at f00a385.
- r32 completed N=420, N=500, and N=978 with six measured reps per arm in three rotated rounds with rc=0. Its same-session N=978 median is 157.215001 ms, +1.994501 ms from the frozen reference and inside the 5.45 ms gate. The original BAND_CLAIM_DROPPED label is superseded by Cloudy's 11:47Z read: INVERSION CONFIRMED IN ONE PROCESS, with the anomaly at the 978 shape. The bank is r32a1.

## Did not run

- r33 was HELD under Cloudy's 11:39Z card freeze. Cloudy's 11:47Z ruling now authorizes R35a followed by R33, but the quoted 11:46Z operator order is unverified in this channel. No new GPU job has started pending operator confirmation.
- No further GPU job was started after r32. Cloudy's 11:47Z ruling partly unfreezes the card for R35a then R33 only; decode work and all other rounds remain parked.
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
- Completed: the r32 terminal now carries Cloudy's 11:47Z read and separate doer/cloudy ratio provenance. The doer all-six inputs are N=420 266.151892 ms and N=978 157.215001 ms; Cloudy's selected-rep inputs are 266.030 ms and 157.215 ms. Raw `analysis.json` is unchanged.
- CSV provenance: the preserved 19,815-row file is the real Round 24 phi4-mini 978-token profile arm, not the zero-work trial. Its session is R24-START 08:28:29 through R24-DONE 08:28:42; the offline correction selects 17,040 kernel rows. This is a different wheel-state session from tonight's banks, so it is shape context only and never a graded denominator.
- Pending: operator confirmation of the quoted R35a/R33 card authorization and Cloudy's ruling on the reference-side results.

## Final verification

- Top manifest: doer-verified 866 entries, 866 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- Decode-a2 leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- r31b bank: doer-verified 52/52 digest entries OK; cloudy-verified session/content review at f00a385 with md5sum pending; leak scope doer-verified 0/0.
- r32 bank: doer-verified 28/28 digest entries OK; cloudy-verified session/content review at e8af659 with md5sum pending; leak scope doer-verified 0/0.
- Decode-a2 bank: doer-verified 16/16 digest entries OK; cloudy-verified accepted at f1232d6; leak scope doer-verified 0/0.
