# R198 source read

STATUS=FILE_ONLY_SOURCE_READ_COMPLETE; PREDICTIONS=NOT_MEASURED; CARD=NONE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN.
BASE_RECORD=a71c6649e3294341acc87da68180ecc17488ca99
OUR_SOURCE_SHA256 hipblaslt_gemm.cpp=46b7d9785a1bb76c192018f5babe1750049a386b9116a65c374967f33788572c; qmm.hip=fbc05e02eab35cc1d29dc4cd58942c1938c56decfaddc8962dd1d851d7feb404.
REFERENCE_HEAD=9ad28c31f576d14d681ab4880dea4d61ad112af1; LEG1_REFERENCE_COMMIT=f10ff3b6aa41c29f3364f78391656225113374af; copied source bytes are content-only and git authorship is unchanged.

## Our engine route

- `mlx/backend/rocm/quantized/qmm.hip:788-829`: should_use_dequant_gemm_path selects the dequant/GEMM route from shape and policy predicates.
- `mlx/backend/rocm/quantized/qmm.hip:3993-4058`: qmm_prefill_use_wmma applies the nearest-M prefill choice map and WMMA fallback.
- `mlx/backend/rocm/quantized/qmm.hip:4105-4110,4222-4265`: The eval path combines the route predicate with the WMMA branch conditions.
- `mlx/backend/rocm/quantized/qmm.hip:4605-4617`: The non-batched down-projection call reaches dequant_rocblas_gemm with Mrun, N, and K.
- `mlx/backend/rocm/quantized/qmm.hip:1529-1577`: dequant_rocblas_gemm calls hipblaslt_gemm_raw and swaps the raw M/N arguments at lines 1570-1576.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:580-655`: The pipe fast path reuses a cached algorithm and workspace before a fresh heuristic.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:765-1035`: The general path requests up to eight algorithms; MLX_ROCM_HIPBLASLT_TUNE can benchmark returned algorithms but is disabled by default.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:985-1005,1131-1156`: The canonical pin can bypass or overwrite the per-shape heuristic; MLX_ROCM_DEQUANT_F32_PIN=0 is the existing kill-switch at lines 394-411.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1165-1177,1250-1264`: Workspace is allocated only for a positive requirement and the selected algorithm/workspace are logged as [gemm-decide].

The R191 bank records 155 K=8192 decisions, 154 pipe and one pin_first, all with algorithm 1ea80100000000000000000000000000 and ws_needed=ws_granted=0. Zero workspace is the selected algorithm's requirement, not an allocation failure. The general heuristic can request eight algorithms, but there is no explicit K-split selector. The existing pin kill-switch is therefore a screen, not proof of a K-split.

## Reference projection and leg-1 independence

- `reference/mmq.cuh:969-1009`: ITER_K is compile-time configuration and the kb0 loop advances by blocks_per_iter=ITER_K/qk.
- `reference/config/mmq-config-rdna4.cuh:83-90`: The Q8_0/J=128/fallback=false configuration uses MMQ_ITER_K and stream_k=false.
- `reference/mmq.cu:255-275`: ne11 selects J_best and ntj/output grid shape, not the K-loop bounds.
- `../r197-accumulation-order/leg1-verdict.json:projection`: R197 leg 1 proves FORMS_NOT_ACCUMULATION_DISTINCT for the reference projection forms at the separate leg-1 reference commit.

The reference K-loop bounds are batch-independent. What still reorders in a true K-split candidate is the partial-sum/fixup reduction and the bfloat16 store rounding; a pure output-tile-only change with unchanged K-loop bounds is the byte-exact control case.

## Candidate change

PROPOSED_MLX_ROCM_HIPBLASLT_K_SPLIT=4 at mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1035 is a new single parameter, not an existing switch. MLX_ROCM_DEQUANT_F32_PIN=0 at lines 394-411 is the smallest existing screen and disables the canonical pin, but does not guarantee K-chunking. The candidate stops if the selected algorithm identity does not change or no K-chunked algorithm is supplied.
