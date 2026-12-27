# R46 measurement-build terminal

- Cloudy’s 23:06Z order was executed as one measurement attempt. The applied guard commit is d757a28; no .patch file was used.
- Build completed with rc=0 at 2026-12-19T23:10:34Z. Wheel version is 0.32.3.dev20261219+d757a28b; libmlx.so MD5 is b11939180c1bb2d06d285c6b4093c60c.
- The 978 probe completed three warmups and ten measured reps with rc=0 at 2026-12-19T23:11:53Z. Session bound was 180 s; per-rep bound was 30 s. Actual records: 10/10.
- PATH GATE PASS: every measured rep has qmm:WMMA=125 and qmm:QMV=1152. No wall was quoted before this gate passed.
- Median wall is 632.818591 ms per eight tokens; min 621.588604 ms and max 634.572364 ms. The pipe denominator is 241.462182 ms; the measured ratio is 2.620777240387896x.
- Pre-registered read: OPTION_1_PRICED_WITH_MEASURED_NUMBER. Probe-family tok/s is 1545.4666059265635 using 978 / (median wall / 1000), which is 16.08336478886226% of the frozen 9609.1 tok/s anchor. This is PROBE_FAMILY_NOT_GRADED. Pipe-side context is 4050.3237065918665 tok/s, 42.150916387506285% of the anchor.
- Every measured stream SHA is adc48af7fc0a03dc, matching the banked pipe and the first eight tokens in harness/pins/phi4-mini.idfull.json. Every measured logits SHA is f245f7d8b56fa1da36dc8c99e319b5d2d52d82a8707c3d5f3984fdb497ad3222, differing from banked pipe b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1.
- Direct logits delta against the banked pipe array: max_abs 0.3729743957519531, mean_abs 0.05940672787417606, fraction_abs_gt_1e-2 0.8881257997440819. The output-gate record is FAIL because logits differ; token-stream equality is true. Stream/logits equality is recorded, not gating, as Cloudy ordered.
- No board, PR, merge, or additional engine route change is made. Raw records, probe, runner, build log, comparison analysis, and manifests are in this bank.
