# R40 fix design

R39c result: the banked join selected all 45,405 expected rows and found MEASURED_KERNEL_PARTITION. Warm N=978 and N=610 contain only Cijk_* matrix launches; cold N=420 and N=366 contain only qmm_wmma_dense_kernel launches. R38 a3 has no profiler trace, so no a3 join is claimed and no new profiled arm was run.

ENGINE CHANGE REQUIRED.

The smallest in-engine route is a C++ change to `kQmmPrefillChoiceMap` at `mlx/backend/rocm/quantized/qmm.hip:3591` or to the nearest-M policy in `qmm_prefill_use_wmma` at lines 3845-3890. Add or adjust the N=420 `(N,K,bits)` entries to `wmma=false`, so the existing dequant+rocBLAS path at lines 4122-4124 and the Cijk route are used instead of the WMMA fallback. The environment-only attempts did not produce that path: N=420 has zero dequant-cache and pin counters, and the WMMA/threshold switches selected quantized variants instead.

Prediction before any build: using the warm wall medians from r33a2 at N=610 (113.4193255 ms) and N=978 (164.6802405 ms), the linear slope is 0.13929596467391311 ms/token and the intercept is 28.448787048913005 ms. The predicted N=420 warm-path wall is 86.95309221195652 ms per rep, about 3.07x below the measured cold N=420 median of 266.942618 ms. This is an extrapolation, not a measured gain or a win claim.

Required output check before any build is approved: compare the complete token stream and logits checksum for the routed N=420 arm against the existing cold N=420 arm. R38 a3 equality is at N=978 only and does not prove N=420 equality. If the N=420 outputs differ, record PRECISION_SUBSTITUTE_C13 and do not claim a win.

No build, GPU card, PR, anchor change, engine change, or percentage claim was made. The operator decision is required before the C++ change or another card.

## Cloudy 13:2xZ amendment

- R39c is accepted and closes the A3 caveat with data. The earlier 143.43-versus-94.90 ms mismatch was a comparison of per-rep deltas across different token counts, not a contradiction. Do not re-litigate it.
- The 86.95309221195652 ms prediction uses warm, profiled walls from r33a2 runner rc=0 at N=610 and N=978. Cloudy notes that the profiler mode is inflated by about 6% and that N=420 lies below the interpolation range. Acceptance is therefore graded on unprofiled reading-board walls at N=420 in the same mode as the accepted cold figure from r33a2 runner rc=0.
- PASS band: at or below 120 ms. FAIL band: above 180 ms. Between those bands: report and Cloudy rules. These are Cloudy's pre-registered bands, not measured results.
- Output gate remains non-negotiable: full token stream and logits checksum for routed N=420 versus cold N=420 must be printed before any speed sentence. A checksum change voids the gain as C13 regardless of wall time.
- Standing note: Cloudy's 11:39Z estimate of about 1.7x for ordinary prompts was an estimate. The current derived prediction is about 87 ms predicted versus 267 ms measured, or 3.1x at that shape, using the derivation above. Quote the derivation with the figure.
- Build remains HELD for the operator. The queue is operator build GO, routed N=420 wall and output measurement of about 2 minutes, then, only if clean, the reading board at N=420/500/610/978 across all seven faces with attempts times seconds pricing and caps, then Cloudy prepares the PR for the operator. No build or GPU card was started in this amendment.
