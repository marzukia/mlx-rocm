# R258c zero-card source read

Status: COMPLETE. No card or build was run for this read.

Evidence on Thebox at candidate head 17b7e4953e37187595d783d51704f4fb879998e1: dequant_cache_cap_grow at mlx/backend/rocm/quantized/qmm.hip:1000-1010 returns immediately when dequant_cache_env_override() is true and otherwise grows the effective cap toward the growth bound. The environment override is set at qmm.hip:1047-1050 and disables that growth path. Insertion and eviction occur at qmm.hip:4443-4463 and qmm.hip:4486-4505, with the eviction loops at 4451-4463 and 4493-4505.

Discriminating prediction for R258b or a footprint arm: with MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=6272581632, effective_cap must remain 6272581632 and dequant_cache_cap_grow must return at 1001-1002. If peak_after_bytes still rises by approximately 1.3 GB between repetitions 2 and 3 while effective_cap is unchanged, the footprint rise is caused by insertion and eviction dynamics rather than cap growth, and R259 should target the insertion path at 4443-4451 and 4486-4493 instead of dequant_cache_cap_grow.
