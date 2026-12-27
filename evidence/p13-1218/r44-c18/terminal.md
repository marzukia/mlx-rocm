# R44 C18 decisive-test bank

## Run ledger and path gate

- Attempt 1: START=2026-12-19T22:33:49Z; all three arms RC=1; named cause=ModuleNotFoundError: r29a2_probe in the copied probe.
- Attempt 2: START=2026-12-19T22:34:01Z; WMMA rc=0 at 22:34:25Z, corrected pipe rc=0 at 22:34:29Z, old/cold pipe rc=0 at 22:34:36Z. Observed elapsed=35 s.
- All three successful arms have complete=true and measurement_complete=true. Knob use is digest-only; speed from the knob run is banned per R37.
- True fused WMMA was not reached at either ordered shape. The dequant-disabled 420 arm is QMV-only; the 978 arm is PREFILL-SELECT plus QMV. The old 420 arm contains fused WMMA; the old 978 arm is identical to corrected pipe.

## Numerical comparisons

- 420 old fused WMMA versus corrected pipe: {"fraction_abs_gt_1e-2": 0.8387216090850927, "max_abs": 0.18477249145507812, "mean_abs": 0.028573789085548727, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- 420 old fused WMMA versus CPU f64: {"fraction_abs_gt_1e-2": 0.8521173224568138, "max_abs": 0.563380903217876, "mean_abs": 0.05660729498283299, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- 420 corrected pipe versus CPU f64: {"fraction_abs_gt_1e-2": 0.9126379558541267, "max_abs": 0.5803753795362354, "mean_abs": 0.06546096856297538, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- 420 dequant-disabled QMV versus CPU f64: {"fraction_abs_gt_1e-2": 0.7866482725527831, "max_abs": 0.4865490855909229, "mean_abs": 0.039672200351152105, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}; this is not a WMMA measurement.
- 978 corrected pipe versus old pipe: {"fraction_abs_gt_1e-2": 0.0, "max_abs": 0.0, "mean_abs": 0.0, "within_1e-2_max_abs": true, "within_1e-2_mean_abs": true}.
- 978 dequant-disabled QMV versus the 978 CPU f64 witness: {"fraction_abs_gt_1e-2": 0.9176413547664747, "max_abs": 0.5522965688256818, "mean_abs": 0.06014170605702292, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}; this is not a WMMA measurement.
- 978 corrected/old pipe versus the 978 CPU f64 witness: {"fraction_abs_gt_1e-2": 0.963131797824696, "max_abs": 0.8331600121880456, "mean_abs": 0.10216368153559285, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.

## Pre-registered reads

- Read 1: NOT_EVALUABLE_NO_TRUE_WMMA_AT_978.
- Read 2: PARTIAL_419_ONLY_OLD_ENGINE_WMMA_CLOSER_TO_F64_THAN_CORRECTED_PIPE.
- Read 3: NOT_EVALUABLE_NO_TRUE_WMMA_AT_978.
- No pre-registered branch is selected. The C18 path gate requires Cloudy's ruling and, for an engine route change, operator approval.

## R38 register correction

- See register-correction.md. R38 was warm-pipe versus cold-pipe, not pipe versus WMMA; its bit-identical result is path identity by construction.
- The R41 read remains M-dependent algorithm/bucket behaviour inside the pipe family. The 15.64% gap does not rank the true-quantized path.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.
