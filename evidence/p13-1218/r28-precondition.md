# ROUND 28 pin precondition (file-only)

`mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:403-410` reads `MLX_ROCM_DEQUANT_F32_PIN` once per process. An absent variable enables canonicalization; the string `0` disables it. The flag therefore changes executing code even when the Python call site prints only metadata.

The applicable gate is at `hipblaslt_gemm.cpp:988-1000` and `hipblaslt_gemm.cpp:1134-1160`: supported dtypes, batch=1, no bias, and the default epilogue. Pin-first skips the per-shape heuristic query; pin injection replaces the algorithm and takes the maximum workspace requirement. These are algorithm, tiling, and allocation-state changes, not merely a fetch/reuse optimization.

The fallback is at `hipblaslt_gemm.cpp:1325-1415`. A failed pinned launch records the shape invalid and retries the original per-shape heuristic when available, or a fresh exact heuristic otherwise. The comments at `hipblaslt_gemm.cpp:383-391` record M-dependent output flips from per-shape tilings. The fallback can therefore produce different numerics from the pinned path; bit identity is a measurement requirement, not a source-level guarantee. A speed delta across the flag is a configuration comparison unless the full token streams and logits checksum match.
