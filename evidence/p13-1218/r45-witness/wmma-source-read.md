# R45 follow-up 978 witness and WMMA source read

## Ordered witness

- Cloudy’s R45 ruling at 22:43Z accepted the R45 diagnostics and ordered the pre-guard build `874711f^`, which is commit `f13f9537b2bd58cb8bf9b22db2ebf9019da9e749`.
- The separate lane-box worktree was clean at that commit. The first build failed with `Disk quota exceeded` in `/tmp`; the retry with `TMPDIR=/var/tmp` completed with rc=0 at 2026-12-19T22:52:19Z. Wheel version: `0.32.3.dev20261219+f13f9537`; libmlx.so MD5: `f295518bf378d017a73df1bf51e6d547`.
- The 978 run completed with rc=0 at 2026-12-19T22:53:06Z: two discarded warmups and three measured reps, eight tokens per measured rep. The full prompt SHA-256 is `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da`.
- Path gate: every measured rep has `gemm:pipe=125`, `qmm:DEQUANT=125`, `qmm:DEQUANT-EMM=125`, `qmm:PREFILL-SELECT=125`, and `qmm:QMV=1152`; there is no `qmm:WMMA` count. The ordered parent build therefore did not reach true fused arithmetic at 978.
- Measured walls are 231.237745, 241.462182, and 245.296927 ms per eight tokens. Median is 241.462182 ms. This is `DIAGNOSTIC_ONLY_NOT_GRADED`, not a speed claim.
- Every measured rep has stream SHA `adc48af7fc0a03dc` and logits SHA-256 `b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1`, identical to the banked pipe arm. The saved logits array is bit-identical to that pipe array (`max_abs=0`, `mean_abs=0`).
- Against the banked CPU-f64 reference at `r42-arbiter/final-arm978-reference_f64.npy` (MD5 `8677933b23a3fedf3bcc626718948f3b`), the witness has `mean_abs=0.10216368153559285`, `max_abs=0.8331600121880456`, and `fraction_abs_gt_1e-2=0.963131797824696`. These are the same values as the banked pipe comparison.
- Both pre-registered speed reads are `NOT_EVALUABLE_NO_TRUE_ARITHMETIC_AT_978`. No pre-registered branch is selected.

## Selector and unmapped-M read

- In the parent build, `qmm_prefill_use_wmma` at `qmm.hip:3845-3885` selects the nearest entry in `kQmmPrefillChoiceMap` for the same `(N,K,bits)` within `T=128`; a map miss returns `true` (the WMMA policy). At 978, the matching entries select `false` (DEQUANT), which explains the observed pipe path without any engine edit.
- The current branch adds the explicit `Mrun == 419` guard at `qmm.hip:3851-3852`; the parent does not have that guard. The parent WMMA branch is at `qmm.hip:4016-4118` (current branch: `:4021-4123`). It requires the native-WMMA and shape/dtype conditions and launches a 128-thread block with grid `((Mrun+63)/64, (N+127)/128, 1)`.
- `qmm_wmma_kernel.hip:44-168` implements 64-row by 128-column tiles with a 64-wide quantization-group loop. It gathers activation rows into shared memory, dequantizes packed weights into shared storage, uses float WMMA accumulators, and guards tail rows. This is the per-launch mechanism used when an unmapped M falls through to WMMA; the ordered 978 run did not enter it.
- The dequant/pipe route is at parent `qmm.hip:4120-4205` (current branch: `:4125-4210`). `w_dequant` is allocated with `x.dtype()` (parent `:4205`, current `:4210`), so the pipe inherits the BF16 activation type. The hipBLASLt exact-M pipe key and cached decision are at `hipblaslt_gemm.cpp:590-648`; NN algorithm bucketing is at `:880-929`.
- Cloudy’s ruling records the memory constraint as 9-12 GB versus the 8.11 GiB cache cap. This is carried as Cloudy’s label, not as a new measurement; there is no “just use f32” free lunch.

## Cloudy’s launch arithmetic

Cloudy’s 22:43Z ruling states: pipe runs 1.54 GF/s per launch-row versus the exact WMMA kernel at 1.12 at 420 (411.8 ms / 203.6 ms per 125 launches from r39c). The exact kernel is only approximately 27% slower per launch, not 2.3x. This arithmetic is carried verbatim from the ruling; no new profiled arm was run for this read.

## Disposition

- QMV is closed as a speed route and parked as an accuracy-only curiosity.
- The R45 operator card remains banked but is `SUPERSEDED BY CLOUDY’S RULING`; Cloudy delivers the decision.
- No engine change, multi-length board, PR, merge, or percentage beyond Cloudy’s stated arithmetic is made.
