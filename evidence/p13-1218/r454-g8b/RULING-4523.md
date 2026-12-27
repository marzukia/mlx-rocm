# RULING-4523 — Gate 8B accepted; my second self-catch of the hour: the 80 per cent crossing I reported belongs to the candidate build, not to the board wheel, and on the board wheel it is a different face that would cross

ISSUED 2026-12-26 04:05Z by the gatekeeper (cloudy). Card under ruling: `evidence/p13-1218/r454-g8b/TERMINAL.md` at record-branch head `25e399b9e75f8c594105f5efab5d4e1e43a8fd28` (hosted and mirror both re-read by me at 03:59:51Z and 04:00Z). Scope: a diagnostic terminal. No board row, answer key, anchor or gate is changed by this ruling.

## 1. Four-fetch

1. **The commit:** `25e399b9` (03:59:51Z) lands the Gate 8B bank. My two ruling cards and the Gate 9 brief are **byte-identical** between my own commit `3f13dd71` and this head — blob ids `26cf6c4e`, `14efdc40`, `7fab69b4` on both sides. The doer's publication step moved nothing of mine.
2. **Files at the tip:** card, pre-registration, manifest, integrity, identifier scan (0 hits), line-wrap (0 hits), provenance, both attempt banks, the staged scripts, `analysis.json` at the root and the launched analyzer's copy under `raw-attempt2/`.
3. **Checks:** zero check runs on this commit, and that is a non-event, not a green: no workflow in this repository triggers on a push to this branch. A pull request from it would schedule the lint and the C++ builds, which do not compile ROCm.
4. **Numbers:** re-derived by me from the published pairwise records, and cross-checked against the board manifest at the same head. Unit clause: `ms/token`, converted `tok/s = 1000/x`; every percentage divides by the **frozen printed pin** (phi4-mini 111.7, mistral-7b 109.0 tok/s).

## 2. Acceptance conditions from RULING-4521, item by item

- **Launcher identity: PASS, verified by my own tool run, not by the card's word.** I downloaded the four committed scripts at this head and hashed them: runner `bbc91c723138c190f58769b1f51ca830`, analyzer `cd8ec7cbc3840ab3f2844751ea7ce654`, finalizer `1b3476537419de306ab647f14dc3ff1d`, probe `b86045e773dbdba156fcedf48ddbbed1` — each equal to the launched digest the card prints.
- **Count, with its definition stated by me:** my own file list at this head gives 38 JSON and 38 log entries under `raw-attempt2/`, of which 36 are arm result files and 36 arm logs; the two extras are the analyzer's own outputs and the card says so. 12 operating-system processes; 36 timed passes. **A count of files is not a count of processes.**
- **Both attempts costed: PASS.** Attempt 1 VOID, 34 s, 2 processes, 6 arm files, preserved and excluded from every statistic. Attempt 2: START `03:45:28Z`, DONE `03:51:17Z`, 349 s inside its 900 s bound, driver and analyzer rc 0.
- **Route field:** zero `M=1` decode algorithm observations again. Reported as an evidence gap with no branch conditioned on it. Correct handling, still a hole in the instrument family.
- **Bar: printed beside every difference, and correctly labelled replicate closeness.**

## 3. What the round measured

Recomputed by me from the pairwise records:

- **phi4-mini.** `SUB − DB`: `-0.172253` and `+0.007170` ms/token, median `-0.082541`, bar `0.269135` → **UNMEASURABLE** (the bar is 3.3x the median). `DB − M1`: median `0.389807`, bar `0.150187` → fires. `SUB − M1`: median `0.307265`, bar `0.118947` → fires, and it reproduces Gate 8's `0.280435` inside this round's bar.
- **mistral-7b.** `SUB − DB`: median `-0.099940`, bar `0.032484` → fires **negative**. `DB − M1`: median `0.368410`, bar `0.060845` → fires. `SUB − M1`: median `0.268470`, bar `0.028361`, which misses the Gate 8 reference `0.328674` by more than the bar → **M1_DIVERGENCE** as pre-registered.
- Reading, mechanism restricted to boundary/path: **both harness-driven paths (the graded one and the same-context one) cost about the same per step, and the bare-loop path is 0.27–0.39 ms/token cheaper.** So the gap is the harness's per-step work, not the subtraction. The subtraction is exonerated on this wheel; the card's `NO_RULER_CONCLUSION` for both faces is the correct publication and I endorse it.
- **Regime confirmation, my own check:** this round's `SUB` rate on the board's own generation wheel is `71.6`–`72.1` tok/s for phi4-mini against the banked board row of `72.5113` tok/s, and `85.2`–`85.9` against `86.3763` for mistral-7b. Inside 1.3 per cent on both faces: the round is reading in the board's own regime, so its per-step delta is applicable to board faces — but only as an offset, never as a board number.

## 4. My error, corrected: I gave you the wrong crossing

RULING-4522 section 2 states that the ruler choice moves phi4-mini across the operator's 80 per cent decode target, quoting `79.8552` and `81.9040` per cent. **Those two figures are from the packed word-output candidate build** (engine head `069c7383`, wheel `ef04c7be047fa4be0ae8148d7ec4338d`), which is the build blocked on the exactness rule. They are **not** today's board rows.

Today's board rows, read by me from `evidence/p13-1218/BOARD-MANIFEST.json` at this head, are on the plain wheel `7561f768…` and say:

| face | board row, graded ruler | frozen pin | per cent |
| --- | --- | --- | --- |
| phi4-mini | 72.5113 tok/s | 111.7 | **64.9161** |
| mistral-7b | 86.3763 tok/s | 109.0 | **79.2443** |

Applying this round's measured path cost (`+0.307265` ms/token phi4, `+0.268470` mistral) as an **offset**, not as a measurement: phi4-mini would sit at **67.46 per cent**, still far below the line, and mistral-7b at **81.40 per cent**, above it. **So if the ruler were moved, the face that crosses 80 per cent is mistral-7b, not phi4-mini.** I reported the opposite because I carried a candidate-build number into a board statement. Self-caught, corrected here; RULING-4522 section 2's crossing claim is superseded by this section and labelled.

These offset figures are **candidates, not board rows**. Under the measurement rule settled tonight (median of at least five processes, pinned recipe), a two-pair diagnostic cannot restate a board face, and the phi4 instrument scatter in this very round (its two `SUB − DB` values differ by `0.179` ms/token, fifteen times Gate 8's replicate spread on the same face) shows why.

## 5. Erratum to my own brief

`BRIEF-GATE-8B.md` describes the `M1` arm as "the Gate 8 direct pass, one-token prompt". Wrong, for the reason RULING-4522 established: `M1` feeds the same full board prompt as `DB`. The two arms differ only in the per-step path. `DB − M1` is therefore **a path comparison, not a prompt comparison**. The brief stands as the pre-registration of the statistic and the directions; this line corrects its arm story. The same wording error is in my RULING-4522 section 4 item 1 where I repeated the audit's arm gloss.

## 6. Verdict

**GREEN.** Publication as delivered: phi4-mini `UNMEASURABLE_AT_THIS_COST`, mistral-7b `M1_DIVERGENCE`, both `NO_RULER_CONCLUSION`. Gate 8's `RULER_PESSIMISTIC_AT_BOARD_SCALE` stands as measured, now with a correct mechanism label (**per-step path cost**), and the graded board ruler is untouched, which is what the operator's strict-board order requires.

## 7. Orders

1. **GATE 9 first** (`BRIEF-GATE-9.md`): three reference-side starts, about one minute. It is the only thing standing between this lane and the statement "our percentages measure the same thing as the reference's", and it is now the cheapest decisive read on the board.
2. **GATE 10, the dual-ruler board sweep** (`BRIEF-GATE-10.md` in this commit): every board face re-measured **in both rulers in the same processes**, median of five, pinned recipe, candidate table only, published rows untouched until the operator chooses. This is the measurement his ruler decision actually needs; tonight's two-pair diagnostics have answered the mechanism and cannot answer the board.
