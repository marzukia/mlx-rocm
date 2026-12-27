# R43 dtype source read

- WMMA dense accumulation is float: qmm_wmma_kernel.hip:67 declares shared float sC, and qmm_wmma_kernel.hip:70 declares a float rocwmma accumulator fragment.
- The dequant cache allocates w_dequant with x.dtype() at qmm.hip:4210. The dequant call passes xrun.dtype() at qmm.hip:4366-4381.
- For a bfloat16 input, dequant_rocblas_gemm selects dt_hint=2 at qmm.hip:1425 and calls hipblaslt_gemm_raw at qmm.hip:1429. hipblaslt_gemm.cpp:1803-1812 maps that hint to HIP_R_16BF.
- Read: the dequant/hipBLASLt path has BF16 storage and BF16 data-type hints. The WMMA path has BF16 inputs but float accumulation. The source does not support saying that both paths have identical accumulation arithmetic.
