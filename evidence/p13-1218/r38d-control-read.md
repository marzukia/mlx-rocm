# R38D control read

Prediction before the source conclusion: the pinned dense N=978 arm is expected to be faster, and the checksums are expected to match if the two kernels implement the same arithmetic. The R38c attempt 2 slowdown and checksum change belong to a quantized-kernel variant, not to a measured dense arm. This is a prediction, not an R38D result.

CONTROL EXISTS.

- Warm/pinned dense target: leave `MLX_ROCM_QMM_DEQUANT_GEMM` and `MLX_ROCM_WMMA_QMM` unset and use the default pin and dequant cache. The required acceptance remains hits>0, inserts=0, and `path=pin_first` on the matrix calls per steady rep.
- Quantized control: `MLX_ROCM_QMM_DEQUANT_GEMM=0` is read at `mlx/backend/rocm/quantized/qmm.hip:486-496`. It makes `use_rocblas_dequant_path()` false, so the dequant+rocBLAS condition at lines 4122-4124 is skipped. Set `MLX_ROCM_WMMA_QMM=0` as the second guard at lines 4029-4053 to disable the WMMA branch. With both switches set, execution reaches the QMV quantized path at line 4422 for the same N=978 shape.
- `MLX_ROCM_DEQUANT_F32_PIN=0` only disables the hipBLASLt pin at `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394-411`; it does not by itself force the QMV route.
- `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0` disables cache reuse at `mlx/backend/rocm/quantized/qmm.hip:1010-1021` and the lookup guard at lines 4207-4209; it does not by itself force quantized arithmetic.

Conclusion: a source control exists for a future two-arm N=978 experiment. No GPU run was started in this file-only turn. Any engine change or new card requires the operator's blessing. R39b remains queued and also requires Cloudy's and the operator's GO.
