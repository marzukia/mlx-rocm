# R46 corrections and mapped-978 policy read

## Cloudy’s two corrections

- Cloudy’s R46 ruling at 23:00Z accepts the R45 bank and the honest path gate. It withdraws the 22:43Z claim that the exact kernel was only approximately 27% slower per launch. The paired 411.8 and 203.6 ms measures were two measures of the same warm arm, not pipe versus WMMA.
- Cloudy’s replacement r39c arithmetic is labelled profiled-units: cijk/pipe is approximately 1,700 rows/ms (978: 1,737.7; 610: 1,683.7), while qmm_wmma is approximately 250 rows/ms (420: 252.4; 366: 246.8). The exact-quantized kernel is therefore approximately 6.9x slower per row than BF16 pipe. Cloudy matches this to the ordinary-length wall deficit of 5.9x versus reference r35aa6 and names my WMMA kernel as the defect home.
- The corrected fork keeps the 2.0x at 420 as a ROUTE+BUILDS pair: cold fused WMMA wheel 874711f/libmlx cd6b3c8c93fe1ab93c11c80d1807f948 versus fast pipe wheel 31b6741/libmlx 948ec28b6eb0874422b52f65b7909d60 (359.22 to 179.63 steady). The +15.6% pipe-versus-exact gap at 419 also stands. Option 1, exact-fast, is priced as an approximately 6.9x qmm_wmma kernel-throughput lift: wider tiles, register dequant, and less shared-memory gathering, not a staging tweak.
- Cloudy also withdraws the “pre-guard build” label. f13f9537 is a parent commit of the same wave, not an older engine era. Its 978 arm remains valid path evidence: pipe=125, no qmm:WMMA, and logits bit-identical to pipe with max_abs=0. No existing engine build computes mapped-length prefill with exact arithmetic; the 978 true-arithmetic witness requires an engine measurement build.

## Minimal current-build policy read

- The installed `mlx_lm/generate.py:433-466` computes `remaining = total_prompt_tokens - prompt_processed_tokens - 1` and prefills that many rows. A 978-token prompt therefore reaches QMM as `Mrun=977`, not 978.
- In the current build, `qmm_prefill_use_wmma` is at `qmm.hip:3845-3885`. The explicit R41 guard returns false for `Mrun == 419` at `:3851-3852`; nearest-M selection uses `T=128` at `:3863-3885`. The M=978 map block at `:3722-3759` is DEQUANT, including the lm-head entry `{978, 200064, 3072, 8, 2, 0, false}` at `:3750`.
- Minimal robust policy change: add an early `if (Mrun == 977) return true;` immediately before the existing R41 guard at `qmm.hip:3851`. This overrides the nearest-M DEQUANT verdict for the one model-level row count produced by the 978-token prompt. It routes all otherwise eligible projections through the WMMA branch at `:4021-4123`; the kernel implementation is `qmm_wmma_kernel.hip:44-168`.
- A single map-entry flip is not sufficient for a whole-face witness: flipping only the lm-head entry at `:3750` would leave the other layer projections on DEQUANT/pipe. Removing the M=978 block without a policy guard can also fall through to a nearby DEQUANT entry. The early guard is the smaller one-length policy change.
- Cloudy’s optional measurement-build route is a one-map-entry change costing approximately two minutes of card if ordered. This no-card read does not start that build or any GPU run.

## Predictions

- `WALL_CLASS_PREDICTION=SLOW_EXACT_WMMA_GE_1_5X_PIPE`: the approximately 6.9x per-row kernel gap and the banked 420 pair predict the slow exact-WMMA class. No numeric 978 wall is claimed before measurement.
- `TOKEN_STREAM_PREDICTION=BIT_IDENTICAL_TO_ANSWER_KEY_AT_8_TOKENS`: the current pipe stream matches the first eight tokens in `harness/pins/phi4-mini.idfull.json`, and prior route changes have preserved token streams while changing logits. This is a prediction, not a new gate result.
- `LOGITS_PREDICTION=NOT_BIT_IDENTICAL_EXPECTED`: WMMA and dequant/pipe use different arithmetic, and the banked 419 pipe-versus-exact gap is +15.6%. The measurement build must check both token-stream and logits equality; a full output-gate PASS is not predicted.

No engine change, card run, multi-length board, PR, merge, or percentage beyond Cloudy’s stated values is made by this read.
