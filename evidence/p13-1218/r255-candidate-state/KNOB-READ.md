# R255 zero-card knob read

Status: COMPLETE. Cause: UNNAMED. No card arm has run.

## Residency

Reachable without a rebuild: true. Use MLX_ROCM_QMM_DEQUANT_CACHE_SIZE=0 for S3.

- mlx/backend/rocm/quantized/qmm.hip:882-899: dequant_cache_capacity reads MLX_ROCM_QMM_DEQUANT_CACHE_SIZE and returns the parsed value.
- mlx/backend/rocm/quantized/qmm.hip:4350-4352: cache_cap and cache_max_bytes gate the cache block.
- mlx/backend/rocm/quantized/qmm.hip:1012-1055: MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES is the alternate byte-cap override.

## Scratch mode

Reachable without a rebuild: false. The existing predicates are stateful; S4 uses the authorized override commit 8bac277c222991fa1e2e129857ba4425910c5013.

- mlx/backend/rocm/quantized/qmm.hip:1000-1009: dequant_cache_cap_grow sets the exceeds-bound state from cumulative insert bytes.
- mlx/backend/rocm/quantized/qmm.hip:1109-1117: dequant_cache_scratch_needed returns false for the byte-cap env override and otherwise tests the growth bound.
- mlx/backend/rocm/quantized/qmm.hip:4390-4394: scratch_mode is packed_read_eligible AND dequant_cache_scratch_needed; no direct environment override exists.
- scratch qmm.hip:969-975: dequant_cache_scratch_mode_override reads MLX_ROCM_QMM_SCRATCH_MODE.
- scratch qmm.hip:4400-4401: scratch_mode is the override OR the existing packed-read predicate.

## Authorized build

Build rc=0; config=PASS; symbol=PASS; import=PASS; elapsed_s=180; wheel_md5=ebeaf5f451e0dc3f22de7e7de6b9d949; core_md5=446b2524e095173b0aa5e4412bebf499.

The original candidate wheel 2c9dfd4e5611b5defd39e3d745d4c95d remains unchanged for S1, S2, S3 and S5.
