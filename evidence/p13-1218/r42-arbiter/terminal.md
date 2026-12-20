# R42 CPU arbiter and reference witness

## Authority and device stamp

- Instrumented default device: Device(cpu, 0); dequantize and matmul DLPack devices: ['(1, 0)'] and ['(1, 0)'].
- Instrumented Python calls after engine load: dequantize=413, matmul=604; the ROCm QMM C++ path is not counted as a Python dequantize call.
- Corrected wheel libmlx.so MD5: 948ec28b6eb0874422b52f65b7909d60; source tree observed by the arbiter: 31b6741fec369e0e740138a47d4689c8bc979e2e.
- The CPU logits and the chunked float64 projection are the authority for the CPU adapter job. The banked GPU logits are compared separately and are not relabelled as the same job.

## Run ledger

- Attempt 1: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=29.708175 s; cause/terminal=RuntimeError: NYI in the quantized adapter path.
- Attempt 2: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=1.601297 s; cause/terminal=RuntimeError: NYI in the quantized adapter path.
- Attempt 3: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=47.171158 s; cause/terminal=HBM full after cache reclaim: unable to allocate 4916772864 bytes.
- Attempt 4: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=53.30254 s; cause/terminal=shape mismatch: cold (1, 200064) versus reference (200064,).
- Attempt 5: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=51.77866 s; cause/terminal=prototype completed; no session RC was recorded.
- Attempt final: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=150.952477 s; cause/terminal=both arms completed; 978-row banked arrays are missing.
- Attempt instrumented: START=NOT_RECORDED; RC=NOT_RECORDED; observed span=126.86128 s; cause/terminal=both arms completed with CPU device and call-count stamps.
- Ordered attempts 1-5 plus the instrumented run: observed total=310.423110 s. All arbiter attempts including the final run: observed total=461.375587 s.
- Reference JSONL run: START=2026-12-19T22:08:19Z; DONE=2026-12-19T22:08:22Z; RC=0.

## M-419 numerical read

- Arm 420 status=COMPLETE; read=F64_RECONSTRUCTION_NOT_SAME_JOB. Cold versus f64: {"fraction_abs_gt_1e-2": 0.8521173224568138, "max_abs": 0.563380903217876, "mean_abs": 0.05660729498283299, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}. Routed versus f64: {"fraction_abs_gt_1e-2": 0.9126379558541267, "max_abs": 0.5803753795362354, "mean_abs": 0.06546096856297538, "within_1e-2_max_abs": false, "within_1e-2_mean_abs": false}.
- Arm 420 CPU logits versus f64: {"fraction_abs_gt_1e-2": 0.0, "max_abs": 2.8190828516017064e-05, "mean_abs": 1.6825059084270683e-06, "within_1e-2_max_abs": true, "within_1e-2_mean_abs": true}. Direct cold-versus-routed GPU delta: max_abs=0.18477249145507812, mean_abs=0.028573789085548727, fraction_abs_gt_1e-3=0.9844949616122841.
- Arm 978 status=COMPLETE_WITH_MISSING_BANKED_ARTIFACTS; read=MISSING_BANKED_LOGITS. CPU logits versus f64: {"fraction_abs_gt_1e-2": 0.0, "max_abs": 1.8220634132148916e-05, "mean_abs": 1.6835882252598786e-06, "within_1e-2_max_abs": true, "within_1e-2_mean_abs": true}. Missing banked arrays: ["<HOME>/tmp-r29/r41a1-control/raw/logits_arm978.npy", "<HOME>/tmp-r29/r41b-control-978/raw/logits_arm978.npy"].
- The 420-row f64 reconstruction is not same-job authority for the banked GPU routes. The 978-row arm has a valid CPU reference and CPU logits check but no banked control/corrected arrays. No speed claim is made.

## Reference text read

- CPU MLX tokenizer decode read=WITNESS_A_STRUCK_NOT_A_CRITERION. The reference CLI text differs from cold and routed at word index 0; the cold/routed word divergence is index 12.
- Cold punctuation anchor: business, and the. Routed punctuation anchor: commerce, but it. Reference at the same window: place of quiet contemplation and patience, where the natural world and human activity blend seamlessly. The boats are moored, engines.
- The later raw-token reference capture is a separate witness and is not substituted for the interactive stdout.jsonl text. Cloudy R43 strikes Witness-A as a criterion; the artifacts are banked but do not decide.

## M-419 code read and prediction

- The existing algorithm-by-M read remains in r41-algorithm-read.md: the corrected Mrun == 419 guard forces dequant+rocBLAS, while exact-M NN and pipe-cache keys can select different algorithms.
- Prediction remains: mapped dequant rows are bit-exact across warm cache states; unmapped true-quantized WMMA rows are bit-exact to that path; M=419 is the predicted bit-difference boundary. The observed output-gate failure and token divergence are consistent with, but do not prove, that prediction.
- The multi-length board remains held. No PR, merge, anchor change, or engine change is claimed by this evidence bank.

Scope (Cloudy R53 acceptance): every error-versus-f64 number in this wave has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype; the witness is not true arithmetic. The accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies to the 0.0566/0.0655 ladder and the 9.7–12.7x normalized contrast.
