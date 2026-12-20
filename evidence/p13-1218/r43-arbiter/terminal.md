# R43 witness strike and dual-device arbiter

## Ruling and authority

- Cloudy R43 strikes Witness-A as a criterion. The earlier reference==neither label is superseded; the artifacts are banked but do not decide. The re-tokenize route is also struck.
- Attempt 1 GPU stamp: Device(gpu, 0); CPU stamp: Device(cpu, 0); both failed before projection because the hidden-state path was not found.
- Attempt 2 GPU stamp: Device(gpu, 0); GPU rc=1 with ValueError: float64 is not supported on the GPU. CPU stamp: Device(cpu, 0); CPU rc=0.
- CPU per-op devices: ['(1, 0)'] for dequantize and ['(1, 0)'] for matmul; Python calls: 25 dequantize and 25 matmul. These stamps precede the numerical results.

## Numerical result

- The CPU f64 reference is bit-identical to the prior CPU reference: MD5 298a21642bc50d6e0190e69598ae6b6b.
- Cold versus CPU f64: {"fraction_abs_gt_1e-2": 0.8521173224568138, "max_abs": 0.563380903217876, "mean_abs": 0.05660729498283299, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- Routed versus CPU f64: {"fraction_abs_gt_1e-2": 0.9126379558541267, "max_abs": 0.5803753795362354, "mean_abs": 0.06546096856297538, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- Routed mean_abs is 15.640517% higher than cold. This is a CPU-reference-only quantitative read, not a dual-device pass.
- Dual-device gate: NOT_EVALUABLE_GPU_INSTANCE_FAILED. No speed claim or multi-length board is made.

## Source read and run ledger

- See source-read.md for the file:line dtype evidence. WMMA accumulates in float; the dequant/hipBLASLt path carries BF16 storage and BF16 data-type hints.
- Attempt 1: START=2026-12-19T22:27:34Z; GPU RC=1 and CPU RC=1; named cause=hidden-state path not found.
- Attempt 2: START=2026-12-19T22:27:48Z; GPU DONE=2026-12-19T22:27:51Z RC=1; CPU DONE=2026-12-19T22:27:57Z RC=0.
- Total observed R43 elapsed time: 14 s. The earlier R42 attempt ledger remains in r42-arbiter/run-ledger.json.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.
