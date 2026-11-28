# S5-2 run 3, step 2 — per-bucket decomposition (M64 vs M128, profiled shadow arm)

Data: trd3c (see step 1), attributor `s52trd-attribute.py` (containment-tree
innermost-window, synthetic-tested). Steady = all 64 steps (M64) / steps ≥100
(M128, n=28). Wall basis: profiled step wall p50 — M64 1859.6ms, M128 1864.0ms
(self-consistent vehicle; the stock record's 2713.3ms is a different env class).

## Per-bucket GPU time, ms/step (p50-basis steady)

| bucket | M64 ms | M128 ms | Δ (ms) | Δ (%) | share of M64 wall | per-call p50 (M64) |
|---|---|---|---|---|---|---|
| GEMM_OTHER (MLP class, 195 call-wins/step) | 980.7 | 980.6 | −0.1 | −0.01% | 52.7% | 980.2 (one ~980ms gemm/step) |
| GDN_GEMM (48×3 KQLinear, 9216 wins) | 609.8 | 609.8 | −0.1 | −0.01% | 32.8% | 3.2 |
| ATTN_GEMM (17×4 KQLinear, 4352 wins) | 139.7 | 139.5 | −0.2 | −0.15% | 7.5% | 2.0 |
| LMHEAD | 43.4 | 43.4 | 0.0 | 0.0% | 2.3% | 43.4 |
| GDN_COMP (layer windows, non-gemm) | 0.12 | 0.12 | 0.0 | — | <0.1% | 0.002 |
| ATTN_COMP (layer windows, non-gemm) | 0.04 | 0.04 | 0.0 | — | <0.1% | 0.002 |
| EMBED | 0.016 | 0.016 | 0.0 | — | <0.1% | 0.016 |
| **in-window total** | **1773.9** | **1773.5** | **−0.4** | **−0.02%** | **95.4%** | |
| inter-step gap / tail | ≈0.0 | ≈0.0 | — | — | — | (copy_v 0.2ms total) |

Deltas are all <0.25ms (≤0.15%), i.e. flat to measurement noise
(±1ms p50). **No bucket grows with depth in the profiled shadow arm.**

## Reading

1. The per-step GPU work is O(1) in context depth: every bucket is flat
   M64→M128. The KQLinear gemms run at M=1 regardless of cache size
   (the `MLX_KQFILE_MMQ_M1=1` path keeps the quantized-GEMM shape fixed);
   the depth-dependent attention (sdpa over 17 full-attn layers + the
   FullLayer64) contributes 0.04ms/step inside the layer windows and its
   gemm projections 7.5% of the step — both flat, because the M=1 attention
   query is a single row and the kernel time is dominated by weight
   streaming, not cache length (and the deferred-execution regime, step 1
   note 2, hides the remainder under the warmup phase).
2. The two large buckets (GEMM_OTHER 52.7%, GDN_GEMM 32.8%) are the fixed
   per-step weight-streaming cost of the 403 KQLinear projections + lm_head;
   they do not scale with depth.
3. Therefore the record's stock-env growth (+1371.3ms M64→M128) is **not
   carried by any per-bucket GPU work** in this measurement; the profiled
   shadow arm does not reproduce the growth at all (+4.4ms, +0.24%). The
   growth is named as host-side (shadow/delivery flush or H2D copy cost
   scaling with the growing state), out of scope for a GPU-side fix ticket
   on this data.

## GATE (10%-of-M64-step-wall filter, per named chunk)

| bucket | share of M64 wall | ≥10%? | Δ M64→M128 | O(depth)? | fix ticket |
|---|---|---|---|---|---|
| GEMM_OTHER (MLP) | 52.7% | yes | −0.1ms (−0.01%) | no | **NO** |
| GDN_GEMM | 32.8% | yes | −0.1ms (−0.01%) | no | **NO** |
| ATTN_GEMM | 7.5% | no | — | — | NO (fails filter) |
| LMHEAD / GDN_COMP / ATTN_COMP / EMBED | <3% | no | — | — | NO (fails filter) |

**GATE verdict: NO** — no bucket is both ≥10% of the M64 step wall and
growing with depth; the profiled per-bucket trace shows no O(depth) GPU
carrier at all.
