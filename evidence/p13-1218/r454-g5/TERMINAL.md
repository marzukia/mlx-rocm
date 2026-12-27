# R454 G5 terminal card

VERDICT: G5 IS NOT A VALID FULL-PRECISION PACKED WIDE-READ PASS. THE ISOLATED BUILD AND THE PACKED_WORD_OUTPUT=0 SCORE AND TIMING BANKS COMPLETED, BUT THE TESTED TREE USED MAIN’S OLDER F32_LOGITS.PY INSTEAD OF THE RECORD BRANCH’S PACKED WRAPPER. NO WIN OR MERGE IS CLAIMED.

## Provenance finding

- Built tree head: 5708a0027ab31b2afe987d608d0153f8447451f5; record head: 8dc849ee46a4b3a26d63f82f8f82b1a5d1d147d3.
- Built harness MD5: d671a0cee1edbd6e3c4f79e594760ac2; record packed-wrapper MD5: 80cda9160219d6d3a02b53aad8b9b230.
- The packed-mode diagnostics recorded the environment flag but the debug wrapper did not print the packed field, and no x=f32 qmm-path trace was present. The tested wheel therefore does not prove the full-precision packed route.

## Completed measurements

- Build: 179 s, rc=0; configuration, dependency, symbol-preflight and import gates passed; 12 float-wide symbols; candidate wheel 274d0b6fc61ba705245c648601538801.
- Score gate with packed_word_output=0: phi4-mini, mistral-7b and gemma-4-e4b each returned one valid result with stream, token and logits checks bit-exact; 3/3 result files.
- Timing: 18/18 result files in 883 s; every pinned output comparison passed. Three families were measured, but the provenance finding prevents a full-precision win verdict.
- Gate 5a and same-harness slope: 3/3 result files in 77 s; all output comparisons passed.
- Profiler attempts are preserved separately: attempt 1 rc=127 for a missing profiler library; attempt 2 rc=134 for unsupported profiler hardware.
- Packed-mode diagnostics are preserved separately and are labeled diagnostic because they changed packed_word_output to 1.

## Timing read (mean of three per-process medians)

- phi4-mini: candidate post 72.620344 tok/s = 65.013737% of anchor (matched 72.762458 tok/s = 65.140965%); control pre 72.632279 tok/s = 65.024422% (matched 72.774417 tok/s = 65.151671%); paired delta mean 1.156253 ms, median 9.525901 ms.
- mistral-7b: candidate post 86.430756 tok/s = 79.294272% of anchor (matched 86.719822 tok/s = 79.559470%); control pre 86.249074 tok/s = 79.127591% (matched 86.537533 tok/s = 79.392232%); paired delta mean -7.287196 ms, median -4.948454 ms.
- gemma-4-e4b: candidate post 50.220331 tok/s = 46.586578% of anchor (matched 50.318609 tok/s = 46.677745%); control pre 50.178871 tok/s = 46.548118% (matched 50.277069 tok/s = 46.639210%); paired delta mean -8.407086 ms, median -10.336067 ms.

## Gate 5a and slope

- Gate 5a: phi4-mini rig=1 route=off, wheel 7561f76800808802b65e8e639e4d7b42, median 8112.326942 ms for 511 decode tokens = 15.875395 ms/token; output gate bit-exact.
- Mistral slope: (median 63-token wall 696.418014 ms minus 32-token wall 338.451602 ms) / 31 = 11.547304 ms/token; times 31 = 357.966412 ms. Direct G4 wall 351.106068 ms; subtracted G4 wall 381.763358 ms; steady prefix match=True. Operator ruling remains required.

## MTP correction

- Original G2 k=2 acceptance remained 0/768. Attempt 1 of the corrected probe failed without a result because the all-cache trim helper returned zero. Attempt 2 restored the full pre-draft cache state and completed in 26 s: 426/594 accepted/evaluated = 71.717172%, 168 rewind tokens, matched-basis rate 42.022840 tok/s = 23.902418% of the frozen anchor. The board was not edited.

## Disposition

- The raw evidence and manifests are banked with scrubbed copies and source lists. The candidate source diff remains applied for review; the failed full-precision gate is not relabeled as a pass.
