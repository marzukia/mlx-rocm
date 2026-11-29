# S5-2 RUN 9c card — the Q2_K file-vecdot residual-structure A/B (measure+fix)

Date: 2026-11-29 (box session, RX 9070 XT / gfx1201, ROCm 10.1 guest userland)
Baseline: the 9b trim build (d57d36c2, venv-s9b2) — the 84B staging trim that
closed the 2x84B double-load at 1138-1142 ms/step.
Fix arm: venv-s9c, lib md5 89fa2af90f91af3bd4eccfab6bd2a079 (build-cache gate
PASS: distinct from all 6 banked libs cdb74a5794 / 461473a3 / bfbb8b01 /
6969f668 / 296cb376 / d57d36c2).

## The residual structure being attacked

The 9b per-kb0 structure: each 256-K step = TWO 128-K vecdot calls. Each call
stages its 84B weight block with a 21 x 4B cooperative load + barrier, and each
128-K window needs its 640-word y-tile loaded global->LDS serially (528 words
of 84B... 10 rounds of 128 threads) + a barrier, with one y tile load and one
sblk load per 128-K half — so per 256-K: 2 serial y-tile loads, 4 barriers, and
a serial 84B load at the 256-K boundary (the first block of the 2nd call is
loaded after the last k of the 1st call, un-overlapped). On top of the kernel,
the host side launched one x-quant kernel per GEMM even when the SAME x
(norm output) was already quantized by the previous GEMM of the step (the
in_proj_qkv/z pairs, the mlp gate/up pairs — ~195/408 GEMMs per step were
re-quantizing identical data).

## The three levers (all in one build)

1. **xquant launch dedup** (kquant_file_gemm.hip + qmm.hip): a per-stream
   "last-quantized-x" cache (stream -> pinned shared_ptr<Data> + K + M +
   dtype). A mmq op skips its x-quant launch when the stream's last mmq
   already quantized the same x (same Data identity, K, M, dtype). Safety:
   the pinned shared_ptr<Data> owns the buffer (its Deleter frees the
   allocation only on last release, so a freed allocation cannot be
   reallocated and re-keyed while cached); the functional graph never writes
   into a live tensor, so the buffer contents are invariant; the xq81 buffer
   is keyed by (x_tiles_pad, stream), and the same (K, M) means the same
   x_tiles_pad, so the cached xq81 data is exactly this x's quantization.
   A mismatch (the next step's norm output) re-quantizes.

2. **y-side load reduction** (mmq-vec-dot.cuh + mmq.cuh): the x_file branch
   no longer does 2 x 128-K calls per 256-K. ONE new function
   `ggml_cuda_mmq_vec_dot_q2_K_file_streamed` runs one continuous
   (kb0_stop-kb0_start)*256 pipeline per CTA. The y-side 2 tile loads per
   256-K are overlapped with the k work: the prologue loads BOTH 128-K half
   tiles in one 2-word cooperative pass (10 rounds x 128 threads, 2 words per
   round), and each subsequent half tile is prefetched during the previous
   window's compute (after the per-k barrier, before the next window reads it
   — one load per 256-K steady state, hidden by 128 iterations of FMA work).
   Shared memory: the y tile is a 2 x (16 x 40-word) double-buffered window
   (5120 B) + 64 B ids + 192 B static sblk.

3. **cross-kb0 double-buffering**: the 84B sblk weight prefetch now SPANS the
   256-K boundary — the last k of one 128-K half prefetches the first block
   of the next half, so the next block's global load overlaps the current
   block's compute (no serial load+barrier stall at the boundary). One
   __syncthreads per k (versus the 4 per 256-K of the 2 x 128-k structure).

Bit-identity argument (levers 2 + 3): the global-K visit order is identical
(kb0*256 + 0..255 sequential; the even 128-half uses the 0-127 tile words,
the odd half the 128-255 tile words — the same y half at each K as the
2-call structure, the k00=0/128 split folded into the window index); the
staged 84B block per K is the same byte-identical copy (the per-k dequant +
FMA sequence is unchanged, moved verbatim); the sum[] accumulation operands
and order are unchanged. Gated at 16/64/128 (3848086972 / 387b252b /
23558e8f).

## Protocol

- A/B: the c7leak-r7.py harness, MLX_KQFILE_MMQ_M1=1, release path (env unset),
  15 s rocm-smi sampler (sclk/mclk), one flock holder, box clean pre /
  inter-leg / post. 7 legs: WIP-SMOKE (base 16) + BASE/FIX x 16/64/128.
- GEMM face: the 64-step trace basis (the run-3 SDK-injected rocprof recipe
  over s52trd.py; the 1.1.0 build — the 1.3.2 tool of record is NO-TRACE on
  this box), s52trd-attribute.py innermost-window rule (step > layer > call).
- Kill face: if the levers do not move the face beyond the session-variance
  class, report and stop.

## Gates

- Build-cache: new lib md5 != all 6 banked — **PASS** (89fa2af9 vs cdb74a5794 /
  461473a3 / bfbb8b01 / 6969f668 / 296cb376 / d57d36c2).
- Import: S9C IMPORT OK 0.32.3.dev20261129+b9cb137 — **PASS**.
- WIP-SMOKE (base 16): md5 3848086972, clean exit, leak line intact — see the
  A/B ledger below.

## A/B ledger (TBD — filling from the box session)

| leg | ms/step p50 | md5 | exit | leak line |
|---|---|---|---|---|
| WIP-SMOKE (base 16) | 1134.16 | 3848086972 | clean | destroyed 16 ... 0 no-destroy |
| BASE-16 | 1142.13 | 3848086972 | clean | destroyed 16 ... 0 no-destroy |
| FIX-16 | TBD | TBD | TBD | TBD |
| BASE-64 | TBD | 387b252b expected | TBD | TBD |
| FIX-64 | TBD | TBD | TBD | TBD |
| BASE-128 | TBD | 23558e8f expected | TBD | TBD |
| FIX-128 | TBD | TBD | TBD | TBD |

## GEMM face (TBD — the 64-step trace legs)

Face: effective GB/s = 5.70 GB (GEMM_OTHER weight traffic / step, M64) /
GEMM_OTHER ms/step. Floors: 25.00 ms (in-run, 228 GB/s) / 15.36 ms (boost,
371 GB/s). 9b proportional reference: GEMM_OTHER ~544.9 ms/step (10.46 GB/s
effective).

| arm | GEMM_OTHER ms/step | effective GB/s |
|---|---|---|
| 9c BASE (d57d36c2) | TBD | TBD |
| 9c FIX | TBD | TBD |

## Verdict (TBD)
