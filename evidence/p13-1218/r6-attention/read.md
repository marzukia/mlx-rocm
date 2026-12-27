# R6 attention source read — no card

STATUS: FILE_READ_COMPLETE; NO_BUILD_PENDING_CLOUDY; NO_PERCENTAGES.

SHIPPED DISPATCH: `mlx/backend/rocm/scaled_dot_product_attention.cpp:246-256` sends qL>4 through `sdpa_flash_wmma` when WMMA is supported. `scaled_dot_product_attention.cpp:264-268` sends the small-qL decode through `sdpa_vector`. `scaled_dot_product_attention.hip:227-263` limits that vector path to qL<=4 and launches `kernel_sdpav_1pass` at line 327. `flash_attention_wmma.hip:671-841` launches `kernel_sdpa_flash_wmma`.

SHIPPED TRACE: the R6 steady rep has 64 `kernel_sdpav_1pass` launches and 31 `kernel_sdpa_flash_wmma` launches, totaling the 95 attention-class launches in Cloudy's partition. Across the 32-layer face this is two vector decode launches plus one WMMA prefill launch per layer. The third and extra launch is `kernel_sdpa_flash_wmma`; it computes fused QK^T, online softmax, and PV for prefill. A separate `logsumexp_kernel` appears twice and computes `log(sum(exp(x)))` at `logsumexp.hip:44-115`; it is outside the 95-launch attention class and is not the per-layer third launch.

REFERENCE NAMES: the two requested banked names are `flash_attn_ext_f16<128, 128, 16, 4, ...>` and `flash_attn_combine_results<128>`. The r146 analysis has two `flash_attn_ext_f16` grid variants, `7680 4 1` and `8192 4 1`, with 32 launches each, totaling 64; r152 has the `8192 4 1` variant with 56 launches for its prompt shape. The raw reference traces also contain `flash_attn_tile<128, 128, 2, 1, ...>` and `flash_attn_combine_results<128>` before the selected steady intervals; those rows are not silently counted in the 64-launch partition.

PREDICTION: riding the reference's two-launch structure removes or replaces the extra `kernel_sdpa_flash_wmma` prefill launch. Attention should move from 28.51 ms to <= 14 ms. The vector and LSE launches are too small to meet that bar alone. No build is authorized until Cloudy prices and authorizes it.
