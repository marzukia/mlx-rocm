# R151 matrix-class code read

STATUS: R151_ZERO_CARD_CODE_READ; source head `44a081276153432ed9e6d562363318114b9f998f`; QMM source diff against the R149 source is empty. No card run, build, PR, merge, answer-key change, precision move, anchor change, or vLLM touch.

## Shipped path

- `mlx/backend/rocm/quantized/qmm.hip:4343-4347` constructs `w_dequant` with the activation dtype, so the phi4 q8full path materializes bf16 weights.
- `mlx/backend/rocm/quantized/qmm.hip:4408-4418` allocates the full-width buffer and calls `affine_dequantize`; `:4432-4450` stores that array in `DequantCacheEntry`, and `:4530-4545` passes it to `dequant_rocblas_gemm` at `:1529`.
- `mlx/backend/rocm/quantized/dequant_packed_kernel.hip:6-34` reads packed 8-bit values and writes full-width bf16 output. The separate tiled path at `qmm.hip:1150-1176` is the 4-bit scratch variant, not the phi4 q8full route.
- `mlx/backend/rocm/quantized/qmm_wmma_kernel.hip:44-150` already has a packed-weight WMMA design that decodes into `sB`; `qmm.hip:3610-3675` already has `qmv_wide_kernel` reading packed `uint4` weights and dequantizing in registers.

## Byte pricing

- The R141 control log has the same 125 QMM calls in every one of 10 reps: 32 calls at `M=977,N=5120,K=3072`, and 31 calls at each of `M=977,N=3072,K=3072`, `M=977,N=16384,K=3072`, and `M=977,N=3072,K=8192`.
- Full-width bf16 weight bytes are `sum(count*N*K*2)=6,272,581,632 B`, exactly matching the banked resident cache and cache peak. Packed 8-bit bytes for the same calls are `3,136,290,816 B`.
- Idealized GEMM traffic is activation `1,060,474,880 B`, full-width weight `6,272,581,632 B`, and output `1,684,754,432 B`, totaling `9,017,810,944 B`. The full-width weight fraction is `0.695576972166783`.
- With packed weights, idealized matrix bytes total `5,881,520,128 B`; the packed weight fraction is `0.5332449345993295`, and the weight-byte reduction is `3,136,290,816 B`.
- This is source/shape arithmetic, not measured DRAM traffic or a wall prediction. Resident cache bytes and per-pass GEMM bytes are named separately.

## Discriminating prediction

- If the packed form is read and dequantized in registers, the dominant `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV...` hipBLASLt/rocBLAS kernels at grid shapes `524288x1x1`, `163840x1x1`, and `98304x1x1` should shrink because their full-width weight input stream falls from `6,272,581,632 B` to `3,136,290,816 B` per pass; the 738-launch dequant-staging class and the full-width cache entry should shrink or disappear.
- `qmv_wide_kernel` is the control prediction: it already reads packed weights in registers, so this specific change should not shrink its weight-read work. A shrink confined to the Cijk family and staging class, with qmv unchanged, supports the packed-read mechanism; a Cijk shrink without a staging/cache change would leave the mechanism incomplete.

Reproduce the byte calculation with `r151_price.py` and the preserved R141 control log. No candidate build is funded by this read.
