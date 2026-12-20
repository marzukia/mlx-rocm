# R92 zero-card launch-config read

STATUS: R92_ZERO_CARD_FILE_READ. No build, no percentage, no wall sentence, no PR merge, no decode, no answer-key change, no vLLM touch, no anchor change.

## Reference launch configuration

SOURCE: evidence/p13-1218/r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv; durations are re-derived from timestamps over 10 passes. Configurations are kept separate by kernel name and grid class.

- PREFILL grid_x=8192: kernel=flash_attn_ext_f16<128, 128, 16, 4, false, false, false, (ggml_type)1, (ggml_type)1>; grid=8192x4x1; block=32x4x1 (128 threads); LDS_Block_Size=0 B; Scratch_Size=232 B; VGPR=256; Accum_VGPR=0; launches=320; total=35.688409 ms; per pass=3.5688409 ms.
- DECODE grid_x=7680: the same kernel and template; grid=7680x4x1; block=32x4x1 (128 threads); LDS_Block_Size=0 B; Scratch_Size=232 B; VGPR=256; Accum_VGPR=0; launches=320; total=58.305444 ms; per pass=5.8305444 ms.
- Other traced attention classes, retained separately in r92-analysis.json: flash_attn_tile<128, 128, 2, 1, ...> uses grid=32x16x24, block=32x2x1 (64 threads), LDS_Block_Size=5632 B, Scratch_Size=32 B, VGPR=128; flash_attn_combine_results<128> uses grid=256x24x1, block=128x1x1, LDS_Block_Size=0 B, Scratch_Size=0 B, VGPR=40.

## Our launcher and profiler reconciliation

- mlx/backend/rocm/flash_attention_wmma.hip:713-719 fixes BM=64, BN=64, WT=16 and launches block=(BM/WT)*d.warp_size(); on the traced RDNA path this is 4x32=128 threads, block 128x1x1.
- mlx/backend/rocm/flash_attention_wmma.hip:663-674 computes the dynamic request. For D=128 the terms are m/l=512 B, Q=16896 B, KV=16896 B, S=17408 B, K2=8448 B, wave_scale=256 B, flag=4 B; total=60420 B. Line 722 passes that value as smem, and lines 749-751 pass static_cast<uint32_t>(smem) to enc.add_kernel_node_ex.
- mlx/backend/rocm/device.cpp:558-569 passes smem_bytes to hipLaunchKernel or assigns kernel_params.sharedMemBytes. No hipFuncSetAttribute call exists in this launcher path.
- The WMMA trace rows report LDS_Block_Size=0, Scratch_Size=288 B, VGPR=160, and a 128-thread block. Therefore the source requests approximately 60420 B dynamically while the profiler prints LDS_Block_Size=0 and Scratch_Size=288 B: the profiler fields are unreliable for these launches and the occupancy story returns. The source does not request 0, so the named gap is not absence of K/V staging; it is the staging and inner-loop structure.

## Candidate re-specification

- ONE structural difference: register-resident S/P fragments replace the LDS S tile and P conversion at mlx/backend/rocm/flash_attention_wmma.hip:317-573. P fragments stay live through softmax and P@V; BM/BN, DW, K2 staging, causal banding, and the WMMA shape stay fixed. This is not same-inner-loop-smaller-buffer: the S store/load, scalar softmax round trip, and P conversion leave the inner loop.
- Rate arithmetic: causal work=5.8766 GFLOP per layer-attention x 32 layers=188.0512 GFLOP per pass. WMMA 38.2 ms/pass=4.92 TFLOP/s; reference prefill 3.5688 ms/pass=52.69 TFLOP/s. The gap is 34.6312 ms/pass and 10.7x. flash_opt 203.1959 ms/pass=0.93 TFLOP/s; reference/flash_opt=56x. The prior 1.85 full-square value is not the ruler.
- LDS budget: the current request is 60420 B. Removing the 17408 B S tile and aliasing V into KV_sh after the K stage gives a new requested dynamic LDS of 43012 B; the register-resident P tile adds no LDS.
- Register budget: the traced WMMA kernel uses 160 VGPR. The new P/softmax allowance is 32 floats per lane (16x64 tile divided by 32 lanes), giving a planning total of 192 VGPR against the 256 cap and a 64-VGPR reserve. This is planning arithmetic, not a measured compiler result; the build must print actual VGPR.
- Discriminating prediction: bit-exact logits, requested LDS=43012 B, VGPR<=256, and WMMA attention GPU time below 19.1 ms/pass in the paired phi4 build. A slower or non-bit-exact result kills this candidate class. No build yet.

PERCENTAGE=NONE WALL_SENTENCE=NONE BUILD=NONE PR_MERGE=NONE DECODE_FROZEN=true ANSWER_KEY=UNCHANGED VLLM=UNTOUCHED ANCHOR=UNCHANGED
