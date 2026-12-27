# R54b llama31 CPU witness guard terminal

- STATUS: COMPLETE; device=CPU_ONLY; wheel_so_md5=7f741814096164ab1883328c11882965; repo_head=4707174e3dd8588b2bc09b8115441e337d687100.
- Weight: packed_dtype=mlx.core.uint32; scale_dtype=mlx.core.float16; dequantized_dtype=mlx.core.float64; bits=4; group_size=64; mode=affine.
- changed_elements=102843547 of 525336576; changed_fraction=0.19576696483436934; max_abs_change=0.000244140625; max_relative_change=0.0038910505836575876.
- Eight samples (f64 and BF16 round-trip hex):
  - row=0 col=2 f64_hex=0x1.9b00000000000p-7 bf16_roundtrip_hex=0x1.9c00000000000p-7
  - row=0 col=3 f64_hex=0x1.9ac0000000000p-6 bf16_roundtrip_hex=0x1.9a00000000000p-6
  - row=0 col=4 f64_hex=-0x1.1180000000000p-6 bf16_roundtrip_hex=-0x1.1200000000000p-6
  - row=0 col=5 f64_hex=0x1.9b00000000000p-7 bf16_roundtrip_hex=0x1.9c00000000000p-7
  - row=0 col=9 f64_hex=0x1.11c0000000000p-6 bf16_roundtrip_hex=0x1.1200000000000p-6
  - row=0 col=10 f64_hex=-0x1.1180000000000p-6 bf16_roundtrip_hex=-0x1.1200000000000p-6
  - row=0 col=16 f64_hex=0x1.5640000000000p-6 bf16_roundtrip_hex=0x1.5600000000000p-6
  - row=0 col=18 f64_hex=0x1.11c0000000000p-6 bf16_roundtrip_hex=0x1.1200000000000p-6
- Pre-registered read: ZERO_IS_SPECIFIC_TO_8_BIT_BF16_COMBINATION_AND_PHI4_CHECKPOINT_PATH_IS_NAMED_PROVENANCE_ITEM.
- Cloudy R54/R54b ruling: the R54b changed>0 read is CONFOUNDED because BF16 is coarser than llama31’s own float16 scale dtype. Cloudy’s sample read shows float16-exact llama31 values and BF16-exact phi4 values. The engine-wide instrument property and arithmetic-path scope hold; the phi4-checkpoint-provenance branch does not fire. Until R55c lands, the scope is measured-on-samples-by-cloudy, not measured-on-counts.
- Scope: no engine change, answer-key change, PR, or merge. Scopes 0.
