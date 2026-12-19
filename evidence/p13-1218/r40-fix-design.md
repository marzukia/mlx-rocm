# R40 fix design

R39c result: the banked join selected all 45,405 expected rows and found MEASURED_KERNEL_PARTITION. Warm N=978 and N=610 contain only Cijk_* matrix launches; cold N=420 and N=366 contain only qmm_wmma_dense_kernel launches. R38 a3 has no profiler trace, so no a3 join is claimed and no new profiled arm was run.

ENGINE CHANGE REQUIRED.

The smallest in-engine route is a C++ change to `kQmmPrefillChoiceMap` at `mlx/backend/rocm/quantized/qmm.hip:3591` or to the nearest-M policy in `qmm_prefill_use_wmma` at lines 3845-3890. Add or adjust the N=420 `(N,K,bits)` entries to `wmma=false`, so the existing dequant+rocBLAS path at lines 4122-4124 and the Cijk route are used instead of the WMMA fallback. The environment-only attempts did not produce that path: N=420 has zero dequant-cache and pin counters, and the WMMA/threshold switches selected quantized variants instead.

Prediction before any build: using the warm wall medians from r33a2 at N=610 (113.4193255 ms) and N=978 (164.6802405 ms), the linear slope is 0.13929596467391311 ms/token and the intercept is 28.448787048913005 ms. The predicted N=420 warm-path wall is 86.95309221195652 ms per rep, about 3.07x below the measured cold N=420 median of 266.942618 ms. This is an extrapolation, not a measured gain or a win claim.

Required output check before any build is approved: compare the complete token stream and logits checksum for the routed N=420 arm against the existing cold N=420 arm. R38 a3 equality is at N=978 only and does not prove N=420 equality. If the N=420 outputs differ, record PRECISION_SUBSTITUTE_C13 and do not claim a win.

No build, GPU card, PR, anchor change, engine change, or percentage claim was made. The operator decision is required before the C++ change or another card.
