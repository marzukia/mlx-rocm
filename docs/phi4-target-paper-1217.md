# Phi-4-mini target paper (12-17, the battery branch 63a66fb class)

Box neon (RX 9070 XT, 16 GB HBM), wheel class fa1459c (the 6ee9bc0 tree, the qmm.hip identical to fa1459c). Every number below carries its report line (the battery GATE2 / the probe / the shim census / the serialized trace); the instrument caveats are in section 7. The drop link (drop.junkyard.sh/e1fa27d07b75463b5b86b2af.html) is transport only - this file is the record (the standing rule: evidence lives in the repo; the eventual PR carries it).

## 1. Status (the anchor-relative position)

| quantity | value | % of anchor | report line |
|---|---|---|---|
| prefill wall (battery GATE2, med3, 8-warm) | 216.7 ms (4513.8 tok/s, 978 tok) | 47.0% of 9609.1 | battery GATE-PARITY phi4-mini (the 11:48Z run) |
| decode (battery GATE2) | 72.83 tok/s | 65.2% of 111.7 | same line |
| probe total (8-warm, med3) | 240.5 ms (4067 tok/s) | 42.3% of 9609.1 | /tmp/xcheck-probe8.log (13:43Z) |

The probe total runs 10.5% above the battery wall at matched warmup (warmup/clock state; the split is stable across runs: 239.3 / 240.5 ms). The 10.5% offset stays named on every use.

## 2. Bucket split (probe absolute buckets; the unserialized cross-check)

| bucket | probe ms | % of probe total | method |
|---|---|---|---|
| attention (the SDPA flash, 32 layers) | 43.1 | 17.9% | plain functional, per-layer med3 (1.35 ms/layer) |
| GEMM projections (the dequant arm: per-call materialization + the Cijk dense GEMM) | 62.7 | 26.1% | plain functional, the model own linears (qkv 3.8 / o 2.5 / gate_up 11.0 / down 9.0 %) |
| rest (residual at the battery wall 216.7 ms) | 110.9 | 51.2% | 216.7 - 43.1 - 62.7 (the probe-absolute rest is 134.7 ms = 55.9% at the probe total) |

The unserialized (shim) census confirms the bucket structure: the steady-state dispatch count is flat across 5 windows (520 each), and the copy/materialize class (44% of counted dispatches) is present in every steady-state prefill (section 5).

## 3. Deletion tests (the shape the op reads), probe absolute buckets (total 240.5 ms) vs the reference 101.8 ms

| test | wall | % of reference |
|---|---|---|
| rest gone | 106.1 ms | 96.0% |
| attn gone | 197.4 ms | 51.6% |
| gemm gone | 177.5 ms | 57.4% |
| all at reference | 101.8 ms | 100% |

NO single-bucket fix: the rest bucket fully gone lands at 96.0% of the reference (just short); every other single-bucket deletion lands at 51-57%. Reaching the anchor requires the rest bucket (56%) AND the GEMM bucket (26%) to move toward the reference per-bucket cost simultaneously.

## 4. Rest-bucket profile (lever a)

| rest component | share of rest | report line |
|---|---|---|
| the copy/materialize chains (copy_gg_byval 72% + copy_g_byval 11% + copy_s/gather/copyBuffer 8%) | 83% | the serialized kernel trace (the distortion caveat, section 7) |
| norm + rope + kv-cache write (rms_norm, rope_freqs, slice_update_op) | 7% | same |
| fused activation (CV2ISigmoid class) | 6% | same |

## 5. The churn discriminator (order 1): per-prefill re-materialization, structural

The steady-state dispatch census (the shim, unserialized, launch counts only) vs the cold first prefill:

| class | cold (first prefill after load) | warm (steady, 5 windows) |
|---|---|---|
| total counted dispatches | 537 | 520 (flat across 5) |
| copy/materialize class (affine_dequantize 129 + copy_g_byval 96 + copy_v 1 + gather 3) | 231 | 229 (flat) |
| affine_dequantize_packed (one per quantized linear, 128 projections + lm_head) | 130 | 129 (flat) |

Verdict: the dequant cache does NOT retain the materialized weights across prefills (the steady-state count is the cold count: 129/129 re-materialized every prefill). This is not a load-time leak (the one-shot float-Multiply kernel: 15 cold, 0 warm, is the only load-time entry). The root-cause hypothesis: the model is 3.9 GB q8 on disk (the 3.8B-param class, verified on disk); the dequantized working set is 7.145 GiB bf16 (the t4090 safetensors-header audit: weights 3.796 GiB + dequant 7.145 GiB = 10.94 GiB full retention = 68.4% of the 16 GiB card), which exceeds the HBM/4 default cap (the 12-12 reframe: 1/4 of HBM-free-at-load, ~3.4 GiB at this load) - so the LRU cannot hold it and churns every prefill. The observed FULL re-materialization (129/129, not the ~72 a 4 GB retention of the set would leave) points to the malloc-failure reclaim under HBM pressure or the weak-source-ref eviction path (the dequant_cache_evict_freed class in the cache code). The dequant cache carried no readable eviction counter; the launch census is the evidence (the counter gap is now closed: the Order A instrumentation, 633d792).

RETRACTED (the t4090 audit, 12-18): the line below is FALSE on recomputed absolutes. The audit read the safetensors header: weights 3.796 GiB, dequantized bf16 7.145 GiB, full retention 10.94 GiB = 68.4% of the 16 GiB card, +logits ~12.2 GiB, under the allocator's own 0.85x13.6 GiB reclaim line; and the pre-12-12 fixed 8 GiB default (this file's history, the DEQUANT_CACHE_FALLBACK_MAX_BYTES class) already fits the working set. The materialize-everything design FITS; the 12-12 reframe (the HBM-aware default) is the suspect mis-sizing, not the design. The cap test that settles defect-vs-policy (cloudy order 3, 12-18, run before anything else): MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=8589934592 (the pre-12-12 fixed 8 GiB) + the malloc-fail debug ON, the phi4 prefill twice back-to-back, the warm-window re-dequant launches (the census method) + peak HBM. Outcome 0-or-few launches + the wall under ~127 ms: the cap was binding - the defect-class is a mis-sized policy, the free win, no pin question at all. Outcome still 129: the cap is not binding; the eviction anomaly (the policy predicts ~57-76, the measured 129 - ~53 unexplained) stands, and the debug lines go in the record before any label.

Superseded (recorded as ruled 12-17, the op arithmetic): the materialize-everything design does not fit on the 16 GB card - the cache-size knob is dead-on-arrival (an infinite cache still churns at HBM pressure); fusion is mandatory, not optional; the no-cache pre-test is RETIRED (the arithmetic kills it cheaper than a run).

## 6. Named structural candidates (in order)

1. The materialization strategy (the rest bucket, 56%): just-in-time/tile dequantization fused into the GEMM prologue (the WMMA-class reading of the quantized weights directly - the WMMA GEMM is 4.6-5.7x slower, so the research question is the hybrid: the dequant arm without the full materialization), or the HBM headroom class (a smaller model quant for the 16 GB card).
2. The copy_gg_byval chain (72% of the rest in the serialized trace; raw-HSA-launched, outside the counted API).
3. Attention (17.9%): the SDPA flash PV-accumulation class is ~49% of the kernel (the FAPHASE phase split at qL=977; the instrument caveat in section 7).

No single-bucket fix exists (section 3): candidates 1+2 together are the rest bucket; candidate 3 is the attention bucket; the GEMM bucket (26%) needs the reference per-bucket cost to be measured (not in the banked anchors - the anchor table carries totals only).

## 7. Instrument caveats (named on every use)

- The kernel-durations instrument (rocprofv3 --kernel-trace) is INVALID on this box for the SDPA flash kernel: the traced wall 2.074 s vs the plain 0.2405 s (8.6x), the SDPA per-dispatch 57.9 ms vs 1.35 ms (43x), the GEMM Cijk per-dispatch consistent (~1x). The 12-12 decomp data is void (fleet mem 802). The serialized-trace proportions are banked with this caveat.
- The FA_PROFILE device-cycle machinery works (the FAPHASE per-phase counters) but the dbg buffer accumulation is unstable (flat stretches, non-monotonic diffs) - the phase split (relative) is informative, the absolute is not.
- The shim dispatch count is a LOWER BOUND: the Cijk (rocBLAS) GEMM and the copy_gg_byval launches bypass the intercepted API (the raw HSA path) - the true per-prefill dispatch total is 520 + the uncounted class.
- The probe total runs 10.5% above the battery wall (warmup/clock state); the split is stable across runs.

## 8. Build probe (cloudy order 2, 12-17): fused tile dequant for one weight class

Face: phi4 (the churn census is on it, the biggest bucket). The minimal piece: a fused tile dequant feeding the GEMM for ONE weight class (the down_proj class: N=3072, K=4096, q8, one call per layer, 32 calls per prefill), the hard bar = BIT-EXACT vs the current dequant arm (the affine_dequantize + Cijk chain) on the 14-slice.

SUMMATION-ORDER RISK (named BEFORE the build, per the order): the current dequant arm's GEMM is the rocBLAS Cijk kernel (the MT64x64x16/32 tile class); its dot-product accumulation order (the K-tile sequence + the FMA chain within the tile + the f32 accumulation rounding) is internal to rocBLAS and not a stable API. A fused tile-dequant GEMM that dequantizes a K-tile just-in-time and accumulates in its own tiling will, in general, sum in a DIFFERENT order - and under the precision rule a fusion that moves values (a silent rounding change) is a GATE QUESTION, not a merge. If the first random-shape A/B comparison (the fused probe vs the current chain on the down_proj shape, random q8 weights + a bf16 activation) is not bit-identical, the probe STOPS and reports - the next step is replicating the rocBLAS accumulation order exactly (the tile + the FMA chain), a bigger build.

## 9. Probe result (the first A/B, 12-17): the 1024-block structure is bit-identical; the per-block FMA chain is the remaining risk

The first A/B (no model involvement: random bf16 W [3072, 8192] + x, the down_proj shape class; the current arm's GEMM class = the full-K Cijk; the tile-sum variant = the f32 partials per K-tile + the f32 accumulation, the bf16 cast once at the end):

| test | diff / 3072 | verdict |
|---|---|---|
| T=8192 (no split) | 0 | identical (trivial) |
| T=1024 ascending f32 | 0 | BIT-IDENTICAL |
| T=1024 DESCENDING f32 | 0 | BIT-IDENTICAL (the partial-sum order is invariant) |
| T=512 | 1 | not identical |
| T=2048 | 1 | not identical |
| T=4096 | 1 | not identical |
| T=1024 bf16 partials | 3070 | broken (the per-block rounding) |

Reading: the rocBLAS full-K Cijk accumulation for K=8192 is structurally equivalent to EIGHT 1024-width K blocks with an f32 partial per block + a final f32 sum (order-invariant in this case). The naive fused staging (its own K-tile granularity: 512/2048/4096) is NOT bit-identical (1/3072 near-tie flips) - the named risk is confirmed at the K-split level. The 1024-block granularity is the identified order that preserves bit-exactness.

Remaining risk (the next probe before any model-path change): a custom fused kernel's per-block FMA chain (the 1024-element dot product in the kernel's own micro-tile order) must replicate the rocBLAS per-block GEMM exactly - the T=1024 test used the rocBLAS per-block GEMM itself (structurally identical per-block computation); a custom per-block kernel is a new FMA-chain risk. If the custom per-block kernel is not bit-identical to the rocBLAS per-block GEMM at K=1024, the probe STOPS and reports (the gate question: the fusion that moves values). The dequant tile must use the existing affine_dequantize_packed formula (bit-identical by construction; the one-hot column probe is invalid for this - M=1 takes the GEMV path, not the dequant arm).

## 10. The fused-kernel ceiling (the non-negotiable datum, before A or B)

The fused kernel's ceiling from the banked numbers: the dequant arm 61.4 ms (the probe GEMM bucket, 26% of the 240.5 ms wall) vs the reference's 101.8 ms for the WHOLE job - fusion cannot mathematically exceed ~1.6x on phi4 alone; if the custom GEMM also underperforms Cijk, less. The reference's per-bucket GEMM cost is not banked (the anchor table carries totals only) - the ~1.6x is the ceiling estimate from the total ratio, recorded as the ceiling of THIS bucket (the other buckets keep their own items). This bound decides whether A/B is worth the campaign at all: the op's bar is structural multiples, and 1.6x is the ceiling of the GEMM bucket.

## 11. A-test result (12-17): the hand repro of the per-block FMA chain is dead; the library-chained 1024-block composition stands (section 9)

The A test (before any fused kernel, per the order): the hand-written 1024-block dot in the natural micro-tile order vs one rocBLAS 1024-block call (random bf16 W [3072, 1024] + x, the f32 partial, the same 3072-element diff bar):

| variant | structure | bit-identical / 3072 |
|---|---|---|
| V0 | single sequential FMA chain over all K | 425 |
| V1 | 16-chunks, sequential FMA within chunk | 425 |
| V2 | 16-chunks, 2-deep FMA tree within chunk | 563 |
| V3 | 32-chunks, sequential | 425 |
| V4 | 64-chunks, sequential | 425 |

None of the five hand orderings reproduces the rocBLAS internal 1024-block FMA tree (the bar is 3072/3072; the best variant is 563/3072 = 18%): the HAND-REPRO of the FMA chain is dead. The relabel (t4090, 12-18): the five hand variants kill the hand-repro of the FMA chain, NOT bit-exact fusion - section 9 shows the library-chained 1024-block composition (rocBLAS's own per-block calls, the f32 partials, order-invariant) IS bit-identical (T=1024 asc/desc 0/3072); that route stands. The ISA-disassembly route (read the library kernel's actual FMA chain, reproduce it exactly, values preserved) is parked as a named future item (op 12-18), no work now.

The fragility argument, stated both-sided (cloudy correction 12-17): (a) the SHARED fragility, an argument FOR B, not merely against A: today's pins ALREADY embed the hidden tree - every stored answer is rocBLAS-codegen-dependent, so a rocBLAS version bump can break the pins whether A exists or not; B (make the tree OURS, explicit, recorded in our kernel) removes that shared exposure. (b) the A-SPECIFIC fragility, correctly stated: a hand-reproducer silently flips values at a library upgrade; its mitigation is the wheel-md5 / build-fingerprint already carried in the run manifest (the loaded_libs_md5 + compiler_flags fields, the v1.11/v1.12 prevention block) - the manifest names the exact build the outputs came from, so a flip is detected, not silent.

Decision fork consequence (as ruled 12-17, SUPERSEDED 12-18): B was the PIN-RESTAGE gate question for the op (the one-line ask): the custom-kernel fusion is worth up to ~1.6x on the worst face (phi4, the section 10 ceiling - the ~2x line is corrected to the ceiling), cost = accepted new deterministic value class (the fused kernel's FMA order is not bit-identical to the current arm; the token stream moves to a new deterministic class). The frozen stamp then needs its one re-capture (the pin re-stage, the op merge act); the gate rule itself is untouched. Do not build on B without the op's yes. The no-cache pre-test is superseded by the 8 GiB cap test (the section 5 correction). STATUS (the op ruling 12-18, the cloudy relay): B is DENIED - no value-class trade, no re-capture on a fused engine; the section 12 build is parked. The library-chained composition (section 9) is NOT a value-class build: the op's denial does not touch it; its speed measurement vs the materialize arm is the second lever (cloudy order 4, 12-18) - measured, not assumed.

B re-capture scope, stated plainly: B moves the streams on EVERY face using quantized linears (all 7 faces - the quantized GEMM is shared by every face's projections), so the re-capture is the FULL sheet, ONCE, after the fused build passes its determinism bar (>= 10 repeats bit-identical + rebuild reproducible) - never before.

## 12. Build green-light shape (recorded so there is no round trip if the op says yes)

Scope: fused tile dequant, ONE weight class (the down_proj probed class: N=3072, K=8192, q8, group 64 - one call per layer, 32 calls per prefill), phi4 (the churn census face, the biggest bucket). The fused kernel: the 1024-block K structure (section 9: the identified order that preserves the current arm's block decomposition), per-block dequant via the existing affine_dequantize_packed formula (bit-identical by construction), the per-block GEMM in the kernel's own FMA order (the section 11 result: NOT bit-identical to the rocBLAS per-block tree - the value class moves), the f32 partial per block + final f32 sum, one bf16 cast.

Gates (all four, in order):
1. The determinism bar: >= 10 repeats bit-identical + rebuild reproducible (the wheel-md5/build-fingerprint in the manifest names the build).
2. A/B vs the current arm with the stream delta RECORDED NOT MATCHED: the 67/478-class knife-edge flips are expected, sized, and banked (the delta is the banked record, not a failure).
3. The face number at the battery (the 14-slice class, the prefill wall + the stream delta vs the current arm).
4. The ceiling claim verified or eaten: if fusion delivers under ~1.4x on phi4, say so as a stated miss (the section 10 ceiling is ~1.6x; the gate is the measured number, not the claim).

DO NOT BUILD stands: the op's answer arrived (the ruling 12-18, the cloudy relay) - B is DENIED. This spec is parked; the value-class gate question is closed as denied.
