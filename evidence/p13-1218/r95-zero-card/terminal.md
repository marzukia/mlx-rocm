# R95 zero-card kernel-schedule comparison

CEILING UNCERTAIN: per-tile matrix-core op counts are already comparable (128 WMMA ops per stage), but total scheduled work is not; the 5.30 vs 52.69 TFLOP/s gap is scheduling, pipelining, and mask/tile decomposition, not a proven instruction-count ceiling.

STATUS: R95_ZERO_CARD_FILE_READ. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change. The ceiling is uncertain; attention is parked after this paper.

## (i) Inner schedule at file:line

- OURS: `mlx/backend/rocm/flash_attention_wmma.hip:113-150` fixes BM=64, BN=64, WT=16 and a 128-thread/four-warp RDNA block; `:633-640` forms the grid. `:188-196` declares 16x16x16 rocWMMA A/B and f32 accumulator fragments. `:271-286` issues QK and `:493-501` issues P@V: 4 N-tiles x 8 D-tiles x 4 waves = 128 WMMA ops per stage per full tile. `:293-300` stores S to global scratch; `:314-369` runs cooperative wave-32 online softmax with shuffle reductions; `:405-435` rescales O through LDS; `:513-550` stores O fragments, normalizes scalar rows, and writes global output.
- REFERENCE: `ref-src/fattn-mma-f16.cuh:151-154` selects the traced D=128, ncols=64 RDNA config: 128 threads/four warps, 64 KV rows per rescale, Q-in-register. `:1150-1156` defines custom `tile<16,8,half2>` A/B and `tile<16,16,float>` KQ fragments; `:673-716` issues QK and `:1028-1064` issues VKQ. The 32x8 VKQ A tile is split into two 16x16x16 instructions by `mma.cuh:1261-1272`, giving 128 ops per stage per full 64x64-query-head tile. `:761-918` runs register/warp-shuffle softmax reductions and `:1404-1429` reduces partial row sums; `:1510-1780` converts VKQ fragments through shared tiles, divides by rowsum, and writes `dstk`.

## (ii) ONE structural difference

A rewrite candidate keeps S/P in registers across softmax and P@V, eliminating the global-scratch S store and scalar P conversion round trip; tile shape and the 128-op stage count stay fixed.

## (iii) Arithmetic and rate basis

Each 16x16x16 WMMA op is 8192 FLOP. Raw source-loop counts include boundary and GQA padding and are not kernel-launch counts:

- OURS: 104,448 causal tiles/stage across 32 layers x 2 stages x 128 ops = 219.043332 GFLOP scheduled; at 35.297547 ms this is 6.2056 TFLOP/s raw scheduled. On the banked causal-work ruler, 188.0512 GFLOP / 35.297547 ms = 5.3276 TFLOP/s, the ordered 5.30 post-R94 class.
- REFERENCE: the mask-scan condition is false for this launch (`fattn-common.cuh:1123`: qL=978, one sequence, no `kv_rows`), so the full square is scheduled. 253,952 raw tiles/stage across 32 layers x 2 stages x 128 ops = 532.575945 GFLOP; at 3.5688409 ms this is 149.2294 TFLOP/s raw. The 3-valid-of-4 GQA population gives 190,464 tiles and 399.431959 GFLOP, or 111.9220 TFLOP/s. On the same banked causal-work ruler, 188.0512 GFLOP / 3.5688409 ms = 52.6925 TFLOP/s, the 52.69 reference class.

The per-tile instruction counts are comparable; total scheduled work and rates are not. The reference full-square schedule and ours' causal block skip are different work populations, so padding, masking, tile decomposition, and pipelining all prevent an op-count-only ceiling claim.

## (iv) Discriminating prediction and cheapest test

With the same 128 ops/tile and causal schedule, a register-resident S/P candidate reaches below 28.24 ms/pass with a bit-exact unprofiled gate; at or above that line the scheduling-only hypothesis is rejected.

0 card minutes for this paper; if ordered, budget 5 card minutes (4 build + 1 paired phi4 run), with actual build duration unknown until the R96 stamp exists. No fourth attention round follows this paper; the matrix leg is the next campaign item if Cloudy accepts the uncertain ceiling.
