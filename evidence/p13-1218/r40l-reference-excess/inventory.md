# R40l reference-excess ranking

STATUS: NO_CARD_FILE_ONLY; R40L_PROJECTION_DERIVED_SUPERSEDED_BY_R40O_MEASURED_TABLE; OPERATOR_DECISION=SHIP_VERSUS_FUND; NO_BUILD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Current funding basis: R40o measured table

The R40l ranking and funding arithmetic below are PROJECTION_DERIVED_SUPERSEDED by the measured R40o table in `evidence/p13-1218/r40o-measured-funding-basis/`. The typed candidate constants 33.24 and 19.45 are retired as funding inputs. The current best measured route lands at 133.7925 ms = 76.07 percent, FAIL; the full-reference attention hypothetical lands at about 107 ms, roughly 95 percent, and no measured route has reached it. The old numbers remain visible below for provenance.

## Derivation artifact for 22.36

- `evidence/p13-1218/r146-reference/scripts/r146_analyze.py:197-204` computes each class gap from `CANDIDATE_SCALED_MS` at lines 10-11.
- `evidence/p13-1218/r146-reference/analysis.json:5257-5263` stores the matrix derivation: `candidate_scaled_ms=84.45`, `reference_kernel_ms_per_pass=62.09478400000002`, and `absolute_gap_ms=22.355215999999984`, which rounds to 22.36 ms.
- This is a historical scaled matrix gap, not the R40k member-1 pair of 66.14220333333331 versus 66.01. For R40k member 1, the rounded 22.36 ms figure is delisted as changelog-derived; the R146 artifact is retained only as provenance context and does not revive the struck bound.

## PROJECTION_DERIVED_SUPERSEDED: historical ranking by banked excess against the reference

PROJECTION_DERIVED_SUPERSEDED historical ranking on Cloudy-supplied class excess: attention 23.795149 ms as SCALED_CLASS_EXCESS, residual/other 4.3973655 ms, and matrix with a two-vehicle excess range of 0.13 to 4.05 ms. No banked path clears 80 percent with margin on this retired basis.

1. PROJECTION_DERIVED_SUPERSEDED: Attention, SCALED_CLASS_EXCESS (not a wall saving). `33.24 wall-ms` from R146 `candidate_scaled_to_wall_ms.attention` versus `9.444851000000002 profiled-GPU-ms/pass` from R146 `reference_kernel_ms_per_pass.attention`. Numeric division: `33.24 / 9.444851000000002 = 3.519377913`, or 351.94 percent. SCALED_CLASS_EXCESS: `23.795149 ms`, rounded to Cloudy's 23.80 ms; it subtracts a wall-scaled candidate from a profiled reference. Coverage of the need: 92.10 percent at 25.836 ms and 96.75 percent at 24.595 ms. This is rank 1 by the supplied class excess, but the wall-basis funding result is the banked R154 closure of `131.42 ms = 77.45 percent`, still FAIL.
2. PROJECTION_DERIVED_SUPERSEDED: Residual/other. `19.45 wall-ms` from R146 `candidate_scaled_to_wall_ms.other` versus `15.0526345 profiled-GPU-ms/pass` from R146 `reference_kernel_ms_per_pass.other`. Numeric division: `19.45 / 15.0526345 = 1.292132616`, or 129.21 percent. Excess: `4.3973655 wall-ms`. Coverage of the need: 17.02 to 17.88 percent. This is not a current funding lever because the scaled historical table has no matching current control counterpart.
3. PROJECTION_DERIVED_SUPERSEDED: Matrix, two-vehicle disclosure. Current control `66.14220333333331 profiled-GPU-ms/pass` from R153 `class_gate.control_matrix_ms_per_pass` is compared with R87 `cloudy_ruling_figures.reference_matrix_ms_per_pass=66.01` and R146 `reference_kernel_ms_per_pass.matrix=62.09478400000002`. Against R87, division is `1.002002777`, or 100.20 percent, and excess is `0.13220333333331 profiled-GPU-ms/pass`. Against R146, division is `1.065181309`, or 106.52 percent, and excess is `4.04741933333329 profiled-GPU-ms/pass`. The matrix excess is therefore the range `0.13 to 4.05 ms` (`0.20 to 6.52 percent` over the reference), never a single figure. Both readings preserve the conclusion. The former target `43.782203333333314 / 66.01 = 66.33 percent` would require beating the R87 reference matrix time by about a third.

## Wall and nesting reconciliation

- Measured wall: `152.86351996473968 wall-ms`, rounded to 152.86 ms, from `evidence/p13-1218/r40i-c9-restore/terminal.md:42`.
- R153 control-prefill profiled classes sum to `55.309909 attention + 6.376390 copies_staging + 66.142203 matrix + 5.724740 other + 0.033080 weight_unpack = 133.586323 profiled-GPU-ms/pass`. This is not the wall. The exact wall minus class sum is `19.27719696473968 wall-ms`; using rounded 152.86 gives `19.273677 wall-ms`.
- A cross-table arithmetic residual using R154 raw attention is `152.86351996473968 - 66.14220333333331 - 35.17849200000001 = 51.54282463140636 wall-ms`; using rounded 152.86 gives `51.53930466666668 wall-ms`. This residual is not a banked kernel class and is not ranked.
- Nesting: matrix and attention are nested inside the measured wall, not independent additive wall budgets. R146 `candidate_scaled_to_wall_ms` and `reference_kernel_ms_per_pass` are different units, so the divisions above are numeric class comparisons, not wall-speed ratios.
- Cloudy's quoted attention-only closure of `131.42 ms = 77.45 percent` is retained as a separate R154 result. Direct subtraction from the rounded R40i wall gives `152.86 - 23.795149 = 129.064851 ms`; the two figures are not silently equated.

## Raw class check not used for funding

R154 raw attention gives `35.17849200000001 / 9.444851000000002 = 3.724621172` and an excess of `25.733641 profiled-GPU-ms/pass`. Its source is labelled `CONTAMINATED_FOR_CLASS_PRICING`, so it is not substituted for Cloudy's banked 23.795149 ms scaled excess. No residual wall value is promoted to a lever without a matching reference table.

PROJECTION_DERIVED_SUPERSEDED FUNDING RESULT (historical): no banked path to clearing 80 percent with margin on the retired typed basis.

PROJECTION_DERIVED_SUPERSEDED FUNDING ARITHMETIC (historical): pinned face `152.8635 ms = 66.58 percent` of the frozen reference face; attention driven fully to reference lands `131.42 ms = 77.45 percent` (FAIL, banked); driving the residual class to reference as well lands `127.023 ms = 80.13 percent`; the optimistic scaled-basis stack lands `81.64 percent`.

PROJECTION_DERIVED_SUPERSEDED BEST HONEST CASE (historical): lands on the 80 percent line with no margin and assumes two independent classes both reach reference exactly; attention's live member is already closed at three data points.

PROJECTION_DERIVED_SUPERSEDED HISTORICAL OPERATOR_DECISION=SHIP_AS_IS_OR_RE_POINT. CURRENT OPERATOR_DECISION=SHIP_VERSUS_FUND under R40o. No build, card, or PR until the operator answers. SCALED_CLASS_EXCESS=23.795149 ms is not a wall saving. The old 22.36 ms figure covers 86.55 to 90.91 percent but is delisted for R40k ranking.
