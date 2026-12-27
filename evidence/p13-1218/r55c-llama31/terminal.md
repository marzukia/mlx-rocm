# R55c llama31 CPU float16/BF16 guard terminal

- STATUS: COMPLETE; device=CPU_ONLY; wheel_so_md5=7f741814096164ab1883328c11882965; repo_head=d3a97051a34be597917e078ae1734c7ae816497e.
- Weight: packed_dtype=mlx.core.uint32; scale_dtype=mlx.core.float16; dequantized_dtype=mlx.core.float64; bits=4; group_size=64; mode=affine.
- FLOAT16: changed_elements=0 of 525336576; max_abs_change=0.0; max_relative_change=0.0.
- BF16: changed_elements=102843547 of 525336576; max_abs_change=0.000244140625; max_relative_change=0.0038910505836575876.
- Mantissa census: float16_exact_samples=8/8; bfloat16_exact_samples=4/8; f64_significand_bits=[8, 8, 9, 11, 10, 9, 8, 8]; third_hex_digits=['0', '0', '0', 'c', '8', '0', '0', '0'].
- Eight samples (f64, float16, and BF16 hex; significand bits):
  - row=0 col=0 f64_hex=0x1.1200000000000p-7 f16_hex=0x1.1200000000000p-7 bf16_hex=0x1.1200000000000p-7 bits=8/8/8
  - row=0 col=1 f64_hex=0x1.1200000000000p-7 f16_hex=0x1.1200000000000p-7 bf16_hex=0x1.1200000000000p-7 bits=8/8/8
  - row=0 col=2 f64_hex=0x1.9b00000000000p-7 f16_hex=0x1.9b00000000000p-7 bf16_hex=0x1.9c00000000000p-7 bits=9/9/7
  - row=0 col=3 f64_hex=0x1.9ac0000000000p-6 f16_hex=0x1.9ac0000000000p-6 bf16_hex=0x1.9a00000000000p-6 bits=11/11/8
  - row=0 col=4 f64_hex=-0x1.1180000000000p-6 f16_hex=-0x1.1180000000000p-6 bf16_hex=-0x1.1200000000000p-6 bits=10/10/8
  - row=0 col=5 f64_hex=0x1.9b00000000000p-7 f16_hex=0x1.9b00000000000p-7 bf16_hex=0x1.9c00000000000p-7 bits=9/9/7
  - row=0 col=6 f64_hex=-0x1.5600000000000p-6 f16_hex=-0x1.5600000000000p-6 bf16_hex=-0x1.5600000000000p-6 bits=8/8/8
  - row=0 col=7 f64_hex=-0x1.1200000000000p-8 f16_hex=-0x1.1200000000000p-8 bf16_hex=-0x1.1200000000000p-8 bits=8/8/8
- Cloudy ruling: {"arithmetic_path_scope": "HOLDS", "engine_wide_instrument_property": "HOLDS", "phi4_checkpoint_provenance_branch": "DOES_NOT_FIRE", "r54b_comparison": "CONFOUNDED_BF16_COARSER_THAN_F16", "scope_before_r55c": "MEASURED_ON_SAMPLES_BY_CLOUDY_NOT_MEASURED_ON_COUNTS"}.
- Scope: no engine change, answer-key change, PR, or merge. Scopes 0.
