# R237 pin-switch precondition

PRECONDITION=PASS; ZERO_CARD_BEFORE_PROOF=true; REBUILD=NONE.

The engine source at build source 25fb6c5091e9fed0d2beae8a1b774bba15e55cca names the exact kill-switch at mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394: `MLX_ROCM_DEQUANT_F32_PIN=0`. The environment read is at line 405; the default is pin enabled, and the value `0` disables it. The binary's debug print is at lines 1125-1129 and emits `[pin-debug] INJECT-POINT ... enabled=0|1` when `MLX_ROCM_DEQUANT_F32_PIN_DEBUG` is set. R237 sets that debug variable in every arm and records the observed value in the per-arm result.

The candidate `python/mlx/lib/libmlx.so` MD5 is 2c9dfd4e5611b5defd39e3d745d4c95d, matching the reused candidate wheel digest. Binary inspection found `MLX_ROCM_DEQUANT_F32_PIN`, `MLX_ROCM_DEQUANT_F32_PIN_DEBUG`, and `[pin-debug] INJECT-POINT`. The driver preflight checks both the build-source tokens and the binary tokens before creating the run directory or starting an arm.
