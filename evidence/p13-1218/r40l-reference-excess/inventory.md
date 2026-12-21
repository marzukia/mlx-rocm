# R40l reference-excess ranking

STATUS: NO_CARD_FILE_ONLY; R40K_BASIS_STRUCK; R146_DERIVATION_FOUND_AS_CONTEXT; NO_BUILD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Derivation artifact for 22.36

- `evidence/p13-1218/r146-reference/scripts/r146_analyze.py:197-204` computes each class gap from `CANDIDATE_SCALED_MS` at lines 10-11.
- `evidence/p13-1218/r146-reference/analysis.json:5257-5263` stores the matrix derivation: `candidate_scaled_ms=84.45`, `reference_kernel_ms_per_pass=62.09478400000002`, and `absolute_gap_ms=22.355215999999984`, which rounds to 22.36 ms.
- This is a historical scaled matrix gap, not the R40k member-1 pair of 66.14220333333331 versus 66.01. For R40k member 1, the rounded 22.36 ms figure is delisted as changelog-derived; the R146 artifact is retained only as provenance context and does not revive the struck bound.

## Ranking by banked excess against the reference

Ranking on the Cloudy-supplied banked excess: attention 23.795149 ms, residual/other 4.3973655 ms, matrix 0.13220333333331 ms. No admissible remaining member reaches the 24.595 to 25.836 ms need.

1. Attention, Cloudy banked excess. `33.24 wall-ms` from R146 `candidate_scaled_to_wall_ms.attention` versus `9.444851000000002 profiled-GPU-ms/pass` from R146 `reference_kernel_ms_per_pass.attention`. Numeric division: `33.24 / 9.444851000000002 = 3.519377913`, or 351.94 percent. Excess: `23.795149 wall-ms`, rounded to Cloudy's 23.80 ms. Coverage of the need: 92.10 percent at 25.836 ms and 96.75 percent at 24.595 ms. This is rank 1 by the supplied excess, but it does not close the need.
2. Residual/other. `19.45 wall-ms` from R146 `candidate_scaled_to_wall_ms.other` versus `15.0526345 profiled-GPU-ms/pass` from R146 `reference_kernel_ms_per_pass.other`. Numeric division: `19.45 / 15.0526345 = 1.292132616`, or 129.21 percent. Excess: `4.3973655 wall-ms`. Coverage of the need: 17.02 to 17.88 percent. This is not a current funding lever because the scaled historical table has no matching current control counterpart.
3. Matrix. `66.14220333333331 profiled-GPU-ms/pass` from R153 `class_gate.control_matrix_ms_per_pass` versus `66.01 profiled-GPU-ms/pass` from R87 `cloudy_ruling_figures.reference_matrix_ms_per_pass`. Division: `66.14220333333331 / 66.01 = 1.002002777`, or 100.20 percent. Excess: `0.13220333333331 profiled-GPU-ms/pass`, covering 0.51 to 0.54 percent of the need. The matrix class is AT PARITY and has no banked headroom. The former target `43.782203333333314 / 66.01 = 66.33 percent` would require beating the reference matrix time by about a third.

## Wall and nesting reconciliation

- Measured wall: `152.86351996473968 wall-ms`, rounded to 152.86 ms, from `evidence/p13-1218/r40i-c9-restore/terminal.md:42`.
- R153 control-prefill profiled classes sum to `55.309909 attention + 6.376390 copies_staging + 66.142203 matrix + 5.724740 other + 0.033080 weight_unpack = 133.586323 profiled-GPU-ms/pass`. This is not the wall. The exact wall minus class sum is `19.27719696473968 wall-ms`; using rounded 152.86 gives `19.273677 wall-ms`.
- A cross-table arithmetic residual using R154 raw attention is `152.86351996473968 - 66.14220333333331 - 35.17849200000001 = 51.54282463140636 wall-ms`; using rounded 152.86 gives `51.53930466666668 wall-ms`. This residual is not a banked kernel class and is not ranked.
- Nesting: matrix and attention are nested inside the measured wall, not independent additive wall budgets. R146 `candidate_scaled_to_wall_ms` and `reference_kernel_ms_per_pass` are different units, so the divisions above are numeric class comparisons, not wall-speed ratios.
- Cloudy's quoted attention-only closure of `131.42 ms = 77.45 percent` is retained as a separate R154 result. Direct subtraction from the rounded R40i wall gives `152.86 - 23.795149 = 129.064851 ms`; the two figures are not silently equated.

## Raw class check not used for funding

R154 raw attention gives `35.17849200000001 / 9.444851000000002 = 3.724621172` and an excess of `25.733641 profiled-GPU-ms/pass`. Its source is labelled `CONTAMINATED_FOR_CLASS_PRICING`, so it is not substituted for Cloudy's banked 23.795149 ms scaled excess. No residual wall value is promoted to a lever without a matching reference table.

FUNDING RESULT: no admissible remaining member reaches the 24.595 to 25.836 ms need.

FUNDING_NUMBER=23.795149 ms (attention); NEED_COVERAGE=92.10 percent of 25.836 ms and 96.75 percent of 24.595 ms; VALID_MEMBERS_REACHING_NEED=0. The old 22.36 ms figure covers 86.55 to 90.91 percent but is delisted for R40k ranking. Attention-only closure remains FAIL at Cloudy's quoted 131.42 ms = 77.45 percent; matrix is AT PARITY; residual/other is below the need and not rankable.
