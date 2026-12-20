# R56 zero-card attention code read

Scope: structure only. No build, dtype move, precision ask, PR, answer-key change, or engine change.

The banked phi4 configuration has hidden size 3072, 24 query heads, 8 key-value heads, 32 layers, and head dimension 128. The graded prefill is causal at 978 tokens, so the GQA factor is 3. Cloudy’s accepted R55 partition reports 31 WMMA attention launches per step, 1.252 ms per launch, and 38.81 ms of attention GPU time per step. Those are Cloudy’s measurements, not new R56 timings.

## Selected kernel and tile cost

`mlx/backend/rocm/scaled_dot_product_attention.cpp:246-256` selects `sdpa_flash_wmma` when WMMA is supported and `q.shape(2) > 4`. The prefill therefore takes the WMMA path rather than the small-query vector path. `mlx/backend/rocm/flash_attention_wmma.hip:713-750` launches `kernel_sdpa_flash_wmma<DT,C,DD,BM,BN>` with `BM=64`, `BN=64`, and `DD=128` for this shape. The device template is `kernel_sdpa_flash_wmma<hip_bfloat16,true,128,64,64>` at lines 113-116. The host grid is `(H, ceil(qL/64), B)` at line 715; the RDNA block is 128 threads from four 16-row WMMA tiles.

`sdpa_flash_wmma_smem` at lines 663-680 computes 60,420 bytes for D=128 using the banked layout formula. Cloudy’s R55 trace gives the per-call cost: one attention launch is 1.252 ms, 2.3 times the average dense launch. The defect is per-call efficiency, not launch count.

## GQA K/V traffic

`FAWmmaParams.gqa_factor` is set to `H / k.shape(1)` at `flash_attention_wmma.hip:700`. The grid at line 715 is indexed by query head `H`, while `bid_kv_h = bid_h / params.gqa_factor` at line 164 selects the shared K/V head. K is staged from that head at lines 245-249, and V is staged from it at lines 547-551. Each query-head block performs its own K/V global-to-shared staging. With 24 query heads and 8 K/V heads, the three query heads in each GQA group re-stream the same K/V head instead of sharing one staged copy.

Causal block skipping exists in the WMMA loop at lines 236-242. The scalar flash alternative also has a whole-block causal skip at `mlx/backend/rocm/flash_attention.hip:104`. The vector one-pass alternative checks causality per key in `mlx/backend/rocm/scaled_dot_product_attention.hip:136`.

## In-tree alternatives

`kernel_sdpav_1pass` is defined at `scaled_dot_product_attention.hip:71`; its vector support is restricted to `query_sequence_length <= 4` at lines 227-255, and its launch grid is `(H, qL, B)` at line 318. Cloudy’s accepted R55 trace records the one-pass variant at 6.4 launches per step and 15.5 us per launch; this R56 read adds no new timing. `kernel_sdpa_flash_opt` is the other in-tree scalar flash path at `flash_attention.hip:42`, with causal block skipping at line 104.

## Named defect and discriminating prediction

**Defect site:** `flash_attention_wmma.hip`’s per-query-head launch grid at line 715 combined with K/V staging at lines 245-249 and 547-551 re-streams each shared K/V head once per query head.

**Discriminating prediction:** KV re-streamed per query head implies that GQA grouping should cut K/V traffic about 3x. A traffic-only upper-bound prediction is `38.81 / 3 = 12.94 ms/step` of attention, a `25.87 ms/step` reduction from Cloudy’s 38.81 ms measurement. This is a discriminating prediction, not a measured speed claim; it does not assert that the full 28.0 ms phi4 requirement is closed.
