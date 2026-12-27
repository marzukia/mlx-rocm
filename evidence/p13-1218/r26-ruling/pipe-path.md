# Pipe-path launch site

The attempt-2 epilogue counter is zero because the live pipe path does not enter `hipblaslt_gemm_epilogue`. The actual route is:

- `mlx/backend/rocm/quantized/qmm.hip:1574` calls `rocm::hipblaslt_gemm_raw` with the active stream.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1784` defines `hipblaslt_gemm_raw`.
- `mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:528` defines the shared `hipblaslt_gemm_impl` execution path used by the raw route.

Instrument law: a stamp site that counts 0 is a MIS-PLACED site, not an absent launch. The attempt-3 repair stamps the shared implementation, and the 125 hipBLASLt launches are counted there.
