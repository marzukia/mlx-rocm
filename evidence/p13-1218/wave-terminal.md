# P13.2b wave terminal - 2026-12-19

## Ran

- Decode-a2 completed all seven faces in 564 seconds with rc=0 and was accepted by Cloudy as a second-session reproduction; its tracked bank is f1232d6.
- r31a was a file-only source read and correction. Cloudy ruled its prediction circular; both band edges are recorded as UNPREDICTED BY THE CONSTANTS.
- r31b completed seven new arms and 42 measured reps in three rotated rounds with rc=0. Its steady N=978 warmup gate passes at -2.673731 ms, its output pin matches, and its read is UNNAMED with transitions 380->400 and 490->610. The bank is included at f00a385.
- r32 completed N=420, N=500, and N=978 with six measured reps per arm in three rotated rounds with rc=0. Its same-session N=978 median is 157.215001 ms, +1.994501 ms from the frozen reference and inside the 5.45 ms gate. The original BAND_CLAIM_DROPPED label is superseded by Cloudy's 11:47Z read: INVERSION CONFIRMED IN ONE PROCESS, with the anomaly at the 978 shape. The bank is r32a1.
- R36a was a no-card source read and a subsequent bank-consistency correction. The earlier T=128 mechanism claim is superseded by UNNAMED; the tracked banks show N=122, 244, and 978 warm and N=420, 489, and 500 cold. The corrected prediction and four-arm path gate are committed in `briefs/r36a.md` before R33.

- R35a attempt 6 passed at 12:45:14Z. Arms N=420, N=500, and N=978 returned rc=0; the N=978 face measured 101.61 ms and 9625.036905816356 tok/s against the frozen 101.778 ms and 9609.1 tok/s gate. The anchor gate passed within plus or minus 5%. Attempts r35aa1 through r35aa5 remain preserved on neon; the later abort was traced to tmpfs disk quota, and attempt 6 disabled core dumps and used root-filesystem TMPDIR. No anchor change or percentage claim was made.
- Amended R33 attempt 1 passed its measurement and coverage gates but failed finalization with rc=2 because three residual host paths remained. Attempt 2 started at 12:51:32Z and returned rc=0 with finalization rc=0. It produced 58,319 CSV rows and 45,405 selected kernel rows; coverage was 0.8984842994394786, inside the 85-100% gate. Status was PARTITION. Medians were N=978 164.6802405 ms PATH_WARM, N=610 113.4193255 ms PATH_WARM, N=420 266.942618 ms PATH_COLD, and N=366 242.0305485 ms PATH_COLD. Both attempt directories are preserved.
- R37 attempt 1 started at 12:53:07Z and stopped at 12:53:48Z. The probe segfaulted with rc=139 during output-gate collection after all 32 measured reps; probe.json was absent, the analyzer returned INSTRUMENT_VOID, and the runner returned rc=1. The failed terminal and all raw files are preserved. No R37 result or causal read is claimed, and no second R37 run was started without operator approval.

## Did not run

- Decode work and all other rounds remain parked. R37 stopped at its failed gate; the next run requires a new operator-approved fix round.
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
- Completed: the accepted-set row names all six members and sources: 152.378 (`lpx23a4b/our.log:1273`), 154.119 (`lpx23a4/our.log:1273`), 154.631 (`r24a1/plain.log:1281`), 155.810 (`lpx22a3/lpx22_phi4-mini.log:1272`), 156.367 (`r28a1/arm_C.log:1529`), and 157.832 (`r28a1/arm_A.log:1529`); median 155.2205 ms and scatter 5.454 ms. LLAMA31 127.8% is labelled `churn_state_label=True`.
- CSV provenance: the preserved 19,815-row file is the real Round 24 phi4-mini 978-token profile arm, not the zero-work trial. Its session is R24-START 08:28:29 through R24-DONE 08:28:42; the offline correction selects 17,040 kernel rows. This is a different wheel-state session from tonight's banks, so it is shape context only and never a graded denominator.
- Completed: Cloudy's 11:58Z R36a defect corrections, four-arm R33 amendment, and R37 pre-registration are recorded in `briefs/r36a.md`, `briefs/r33.md`, and `briefs/r37.md`.
- Completed: Cloudy's 12:10Z R35a anchor gate, six-minute cap, and revised four-shape R37 protocol are recorded in `briefs/r35a.md`, `briefs/r33.md`, and `briefs/r37.md`; the arbitrary `420` knob value is removed.
- Completed: Cloudy's 12:52Z ruling confirmed the authorization chain complete using operator line 1583824234499809385 and the approved R37 knob-on value 2048. R35a and amended R33 ran; R37 stopped at its named segfault gate.

## Final verification

- Top manifest: doer-verified 1051 entries, 1051 OK, 0 failed, 0 absent; cloudy-verified not claimed for this wave.
- Tree leak scope: doer-verified 0 operator-six hits and 0 broad-home hits across tracked and unignored files; cloudy-verified not claimed.
- Decode-a2 leak scope: doer-verified 0 operator-six hits and 0 broad-home hits; cloudy-verified not claimed.
- Preserved attempt banks: r35aa1 through r35aa6, r33a1, r33a2, and r37a1 have passing internal digest checks; raw files remain on neon.
- r31b bank: doer-verified 52/52 digest entries OK; cloudy-verified session/content review at f00a385 with md5sum pending; leak scope doer-verified 0/0.
- r32 bank: doer-verified 28/28 digest entries OK; cloudy-verified session/content review at e8af659 with md5sum pending; leak scope doer-verified 0/0.
- Decode-a2 bank: doer-verified 16/16 digest entries OK; cloudy-verified accepted at f1232d6; leak scope doer-verified 0/0.
