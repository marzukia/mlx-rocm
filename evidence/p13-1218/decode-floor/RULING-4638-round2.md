# RULING-4638 - the floor wheel round-2 re-measure: FAIL (regression)

DATE 2026-12-27. Four-fetch of the round-2 terminal (banked on the floor
branch at f43a4386).

## The four-fetch (all at source, this turn)

1. COMMIT: f43a4386 on the floor branch (on top of 86ce8545), evidence-only
   (round2 dir, score-gate dir, LOG-MANIFEST.json). Bare mirror verified at
   f43a4386; hosted to be confirmed.
2. FILES AT TIP: round2/ (45 per-run files, session.log, round2-analysis.json,
   REPORT.md), score-gate/ (14 files, comparison.txt), LOG-MANIFEST.json
   naming all 46 raw probe logs with md5 and size. All present and read.
3. CI: floor-branch evidence commit; no CI applies.
4. NUMBERS vs the banked board:
   - Candidate arm (258678ea) consistent with the round-1/R453c banked
     values: gemma 60.42 (vs 60.39), nemotron 60.43 (vs 60.30), qwen35
     94.53 (vs 94.72), llama32 148.96 (vs 148.57), phi4 89.35 (vs 89.33).
   - Floor arm (f199ddcf): gemma 14.85/15.42, nemotron 15.41/15.43, qwen35
     22.07/22.81, llama32 27.15/27.10, phi4 14.75/14.83 (on/off).
   - Paired (floor_on minus candidate): +26041, +24699, +17769, +14332,
     +28930 ms (3-SE 3924, 129.9, 1522.6, 1990, 261.7) -> 6.6x to 190x,
     all significant. The floor wheel is 3.9x to 6.1x slower on all five.
   - Wide attribution (floor_off minus floor_on): -1370, -33.5, -775.8,
     +26.7, -195.4 ms (3-SE 3992, 265.4, 1594.7, 77.5, 437.0) -> 0.13x to
     0.49x, all within noise. The wide route (the lever) is timing-neutral.
   - MEMORY: model file bytes byte-identical across arms for every face;
     cache peak candidate 0 to 6.27 GB, floor 8.79 to 10.71 GB. The larger
     floor cache peak is part of the regression signature (the 12-20 format:
     the "no memory impact" claim is false for the floor wheel).

## The verdict

FAIL (regression, C3 standard bend). The floor wheel (candidate plus PR #23)
is 3.9x to 6.1x slower than the candidate wheel on all five faces. The wide
route (the lever) is timing-neutral (within noise on all faces). The
regression comes from the PR #23-side engine changes (a6840962 repo cleanup
plus 9b04fa19 small-M dispatch fix), not from the candidate code.

## The 80% floor gate

The floor wheel is far below the 80% line on all five faces (14.75 to 27.15
tok/s vs lines 76.4 to 152.4). The floor as merged does not meet the 80%
decode floor. The regression must be fixed first.

## The C9 default (round 2, first fix)

Rollback to known-good (the candidate wheel, without the PR #23 fix) plus
minimal rebuild (base plus only the minimal new piece). The PR #23 fix is
the minimal new piece, but it is causing the regression. So the plan: bisect
a6840962 versus 9b04fa19 to find the regressing hunk, restore the fast decode
path on the floor branch, and re-measure at board protocol. This is the C9
default round 2 fix (the doer's stated NEXT). Round 3 and beyond each carry a
named data-backed reason and operator visibility within the hour (C12).

## The score gate (RULING-4637, finalized by this fetch)

The score-gate artifacts are banked in the same terminal. The method is
validated by controls (the original inline wheel reproduces the banked 12-26
keys exactly). The floor wheel is token-bit-exact for 6/7 faces in both wide
configs; qwen35-4b differs in tokens (diverges after 12 tokens); logits
digests differ for all seven (the small-M fix, not the lever); wide on/off
outputs identical for every face. The answer-key question remains the
operator's open decision (C18).
