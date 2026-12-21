# R40m vehicle origin

STATUS: FILED_NOT_YET_DURABLE_UNTIL_COMMIT; REFILE_TARGET=candidate/r116-retile off 91a6f836; NO_BUILD_CARD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

The ephemeral report link returns 404 and the bank-link page prints Page deleted. This refiled commit will be the only R40m copy; bank first, link second.

## Corrected falsifier row

FALSIFIER ROW (CORRECTED IN PLACE): At dafc8753 over `evidence/` and `harness/`, literal 84.45 has two Python carriers, not zero: `evidence/p13-1218/r146-reference/scripts/r146_analyze.py` and `evidence/p13-1218/r152-reference/scripts/r152_analyze.py`. Both already exist at 9d81a9da, so r146_analyze.py is not an addition of 6bf753a5. The hand-typed projection chain predates dafc8753 by at least two banks and has at least two carriers; r152_analyze.py has not been ranked. Counts at dafc8753: 84.45 total files=13, Python carriers=2; 33.24 total files=15, Python carriers=2; 19.45 total files=13, Python carriers=2. At 91a6f836 tracked tree: 84.45=17, 33.24=18, 19.45=16; excluding `GATE-CHANGELOG.md`: 16, 18, 16. Asymmetry: `62.09478400000002` is the measured median of reference profiled kernel rows inside the R146 run, while `84.45` is typed. The two reference table figures `62.09478400000002` and `66.01` are both measured; their vehicle question remains open, so the matrix excess stays a RANGE.

## Derivation lines

Verified at 7a2bf49: `evidence/p13-1218/r146-reference/analysis.json:5257-5263` stores matrix `candidate_scaled_ms=84.45`, `reference_kernel_ms_per_pass=62.09478400000002`, and `absolute_gap_ms=22.355215999999984`.

`evidence/p13-1218/r146-reference/scripts/r146_analyze.py:11` builds every class gap from hard-coded `CANDIDATE_SCALED_MS` values: matrix 84.45, attention 33.24, other 19.45, against reference medians. This is mechanical arithmetic on typed constants; no wall or percentage may rest on it.

## Counts per pattern

At dafc8753 over `evidence/` and `harness/`: 84.45 total files=13, Python carriers=2; 33.24 total files=15, Python carriers=2; 19.45 total files=13, Python carriers=2.

At 91a6f836 tracked tree: 84.45=17, 33.24=18, 19.45=16. Excluding `GATE-CHANGELOG.md`: 84.45=16, 33.24=18, 19.45=16. The extra tracked-tree 84.45 carrier is `GATE-CHANGELOG.md`.
