# R15 no-card memory-pipeline read

STATUS: SHIPPED_FLAG_OFF_SOURCE_READ_COMPLETE; NO_CARD; NO_BUILD; PREDICTION_IS_UNDER_8_MS.

## 1. Traffic arithmetic

The shipped path uses `SCORE_FLOATS=BLOCK_M*S_PAD` and `V_FLOATS=CHUNK_N*KV_PAD*sizeof(T)/4` at `mlx/backend/rocm/flash_attention_wmma.hip:190-199`. For phi4 D=128, `BLOCK_M=64`, `CHUNK_N=64`, `S_PAD=64`, and bf16 `T`, one full 64-column tile is `64*64*4 = 16384 B` for S and `64*64*2 = 8192 B` for V. The host scratch stride is `staging_floats=4096` floats = 16384 B per workgroup at `:945-950`.

Cloudy's subset is arithmetically consistent when the full-tile figures are assumed: S write 16384 + S read 16384 + V write 8192 + V read 8192 = 49152 B per workgroup/chunk. With 384 workgroups, 7.6 causal-visible chunks, and 32 layers, it gives 143.445 MB/layer, 4.590 GB/prompt pass, and 2.564 ms at 1.79 TB/s. The rounded ~140 MB/layer, ~4.5 GB, and ~2.5 ms figures are therefore confirmed for that subset. The 7.6 chunk count and 1.79 TB/s are Cloudy-supplied inputs, not new measurements.

The code implies more accesses than that subset. The score store at `:512-516` writes 16384 B; the max pass at `:550` reads 16384 B; the exp pass at `:573-577` reads 16384 B and writes 16384 B of P; P conversion at `:683` reads another 16384 B. Full-tile S_global traffic is therefore 81920 B per chunk: 32768 B written and 49152 B read. Causal masking can reduce the two read passes, so this is a full-tile upper bound.

V is streamed in two DW slices for D=128 at `:706-710`. Each slice has an 8192 B global-to-scratch write and an 8192 B WMMA read, so full V_global traffic is 32768 B per chunk: 16384 B written and 16384 B read. S_global + V_global traffic is 114688 B per chunk, not 49152 B. Including the two K global-to-LDS loads of 8192 B each gives 131072 B per chunk. At the same 384 workgroups, 7.6 chunks, 32 layers, and 1.79 TB/s, S+V is 334.705 MB/layer, 10.711 GB/prompt pass, and 5.984 ms; S+V+K is 382.521 MB/layer, 12.241 GB/prompt pass, and 6.838 ms. These are bandwidth-equivalent prices, not measured kernel times.

## 2. K/V load sites and buffering

K is loaded from global memory into `KV_sh` by `load_tile` at `:477-480`, inside the shipped `for (int dc = 0; dc < N_DCHUNKS; dc++)` loop at `:459`. V is loaded from global memory into `V_sh` by `load_tile` at `:709-710`, inside the shipped PV loop at `:706`. The WMMA V reads are at `:726-728`. The helper comment at `:41-44` says the per-element path prevented global-load pipelining and names the serialized per-load latency; the K2 comments at `:468-476` do not declare or use a second K buffer in this path. There is no active prefetch or double-buffered K/V load in the shipped path.

A second K buffer in LDS cannot fit the current 16384 B request. Q_sh is 8192 B and one K/P region is 8192 B, already totaling 16384 B; a second 8192 B K region makes 24576 B. The existing 24576 B / 2-block key128 layout is the occupancy-price evidence, not a new R15 measurement. A second V buffer can remain in global scratch without increasing dynamic smem, but the per-workgroup stride grows from 16384 B to 24576 B and total scratch from 6291456 B to 9437184 B. Thus the occupancy-neutral prefetch member is a global V double buffer; an LDS V buffer has the same +8192 B occupancy problem as K.

With a second global V buffer, the next V slice's global-to-scratch load can overlap the current slice's PV WMMA work instead of waiting behind the workgroup synchronization at `:712-714`. The current barriers and single-buffer reuse prevent that overlap. No second buffer changes the byte count; it changes whether the load latency is hidden.

## 3. Discriminating prediction

The cheapest occupancy-neutral structural member is the global V double buffer. All V round-trip traffic is 32768 B per chunk, or 3.060 GB per prompt pass at the stated workgroup/chunk/layer counts; at 1.79 TB/s that is 1.710 ms of bandwidth-equivalent time. One DW slice is 16384 B per chunk, 1.530 GB, and 0.855 ms. PREDICTION: global V prefetch can hide at most 1.710 ms of bandwidth-equivalent V traffic per prompt pass, below the 8 ms bar and below a 2 ms item. Actual overlap latency is unmeasured; no build is proposed to chase this sub-2 ms member. A K prefetch member has a smaller 0.855 ms all-K-load bandwidth price but requires the 24576 B LDS layout and its occupancy cost.
