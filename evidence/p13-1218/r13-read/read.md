# R13 CPU source read — no card

STATUS: R13_READ_COMPLETE; CURRENT_TWO_CHUNK_LAYOUT_CANNOT_HOLD_16384_B; SERIALIZED_FLOOR_IS_16384_B_BUT_NOT_IMPLEMENTED; NO_R13_BUILD; NO_SPEED_PERCENTAGE.

## 1. The +8192 B dynamic-smem delta

`mlx/backend/rocm/flash_attention_wmma.hip:657-664` defines `sdpa_flash_wmma_smem_r159` as `(BM * DW * Q_CHUNKS + BN * DW) * sizeof(uint16_t)`, with `Q_CHUNKS=1` for D=128/DW=64. At the phi4 shape, the Q region is `64*64*1*2 = 8192 B`; the KV/K-P region is `BN*64*2`. The shipped call uses `BN=64`, so its request is `8192 + 8192 = 16384 B`; the KEY128 call at `:722-728` and `:743` uses `BN=128`, so its request is `8192 + 16384 = 24576 B`. The +8192 B is therefore the additional KV/K-P region, not the global V scratch.

The global-scratch terms are separate: `:191-199` defines `V_FLOATS=(BLOCK_N*KV_PAD*sizeof(T)+3)/4`, `SCORE_FLOATS=BLOCK_M*S_PAD`, `STAGING_FLOATS=max(SCORE_FLOATS,V_FLOATS)`, and `V_STRIDE=KEY128 ? STAGING_FLOATS+V_FLOATS : STAGING_FLOATS`. For the current KEY128 template these are `V_FLOATS=4096` floats (16384 B), `SCORE_FLOATS=8192` floats (32768 B), `STAGING_FLOATS=8192` floats, and `V_STRIDE=12288` floats (49152 B). The host repeats the same calculation at `:772-777`.

## 2. Can the two 64-column chunks serialize through one staging region?

The current tree cannot do so as written. The full S GEMM and S-global store at `:246-354` precede the half loop at `:357`; P conversion at `:498-519` uses the full 128-column KV region; V staging at `:534-544` can overwrite S before the second chunk is consumed. R11's separate V allocation fixed that alias exactness failure but did not reduce either memory footprint.

A serialized member is feasible only by moving K staging, the 64-column S GEMM/store, online-softmax `(m,l)` update, register rescale, P conversion, V staging, and PV accumulation into each half iteration, then reusing the same bytes for the next half. The host request must describe that serialized layout; passing BN=64 while leaving the current BN=128 kernel would under-allocate its KV_sh region. The LDS floor is one 64-column K/P region: Q_sh 8192 B plus KV_sh 8192 B = 16384 B. The global floor is one 64-column S region of 16384 B, with V reusing it only after the PV barrier; a separate V region would not return to the shipped global total.

Required synchronization, using the source's existing visibility pattern: Q/K scalar writes to WMMA need `rocwmma::synchronize_workgroup()` at `:294` and `:311`; the head-dim loop needs `__syncthreads()` at `:331`; S-global stores to scalar softmax need `__threadfence()` plus `rocwmma::synchronize_workgroup()` at `:353-354`; online-softmax state to rescale/P needs the same pair at `:422-423`; P scalar writes to WMMA need the pair at `:518-519`; V scalar writes to WMMA need the pair at `:543-544`; WMMA iteration and V-slice reuse need `__syncthreads()` at `:559` and the end-of-chunk barrier at `:565`. The new serialization boundary must also have `__threadfence()` plus `rocwmma::synchronize_workgroup()` before the next chunk reuses S_global, V_global, or KV_sh; a plain `__syncthreads()` is not the source's WMMA visibility guarantee. R159's register rescale bypasses the LDS rescale staging and its barriers at `:466`, `:482`, and `:491`.

The extra latency is one serialized second-chunk K/S/softmax/P/PV pipeline per 128-wide K block, plus the reuse barriers; chunk 1 cannot overlap chunk 0's PV. `EXTRA_LATENCY=UNMEASURED_ON_CPU_READ`; no millisecond estimate or speed sentence is invented.

## 3. Global-scratch growth and return to the shipped number

The phi4 shape has `workgroups=1*24*ceil(978/64)=384`. Shipped: `score_floats=64*64=4096`, `v_floats=2048`, `staging_floats=4096`, `scratch_stride=4096` floats, so `384*4096*4 = 6291456 B`. Current KEY128: `score_floats=64*128=8192`, `v_floats=4096`, `staging_floats=8192`, and `scratch_stride=8192+4096=12288` floats, so `384*12288*4 = 18874368 B`. The printed `per_workgroup_scratch_bytes=32768` is only the staging region; the actual allocated stride is 49152 B.

With serialized 64-column chunks, `score_floats=4096`, `v_floats=2048`, `staging_floats=4096`; aliasing S and V only after the PV barrier gives `scratch_stride=4096` floats and `384*4096*4 = 6291456 B` with KEY128 still true. Keeping a separate V region would instead give `(4096+2048)*4*384 = 9437184 B`, so separate V alone is insufficient.

## 4. Launcher-print occupancy and the stop condition

The only launcher-print values available are from the R12 mechanism bank: control prints `dynamic_smem=16384`, `blocks_per_CU=4`, `registers=177`; KEY128 prints `dynamic_smem=24576`, `blocks_per_CU=2`, `registers=253`. No R13 build or launcher print exists. The serialized request floor is 16384 B by the region arithmetic above; R13 `blocks_per_CU=NOT_MEASURED_NO_BUILD` and `registers=NOT_MEASURED_NO_BUILD`, not a guessed 4 blocks or 177 registers. If the existing two-chunk loop is retained without the required restructuring, 16384 B is unreachable: its floor is 24576 B dynamic smem, 49152 B global stride per workgroup, and 18874368 B total scratch. STOP here; no build or workaround until Cloudy rules this read.

PREDICTION (pre-registered): with KEY128 and dynamic_smem <=16384 B / 4 blocks per CU, steady attention falls from 27.72 ms to <=20 ms and the wall is >=8 ms faster than the same-wheel flag-off control.
