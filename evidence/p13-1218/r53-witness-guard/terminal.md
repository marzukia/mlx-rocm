# R53 witness guard terminal

- FINAL GUARD: PASS. Verdict: DTYPE_STORY_LEGITIMATELY_DEAD_AND_CHECKPOINT_WEIGHTS_LE_8_SIGNIFICAND_BITS. CPU-only; rc=0.
- BF16 round changed 0 of 614596608 dequantized weight elements; max_abs_change=0.0; max_relative_change=0.0. Relative formula: abs(f64-bf16_roundtrip)/max(abs(f64),1e-30).
- Eight sample values (f64 and BF16 round-trip):
  - row=0 col=0 f64=-0.16796875 bf16_roundtrip_f64=-0.16796875 f64_hex=-0x1.5800000000000p-3 roundtrip_hex=-0x1.5800000000000p-3
  - row=0 col=1 f64=0.033203125 bf16_roundtrip_f64=0.033203125 f64_hex=0x1.1000000000000p-5 roundtrip_hex=0x1.1000000000000p-5
  - row=0 col=2 f64=0.10546875 bf16_roundtrip_f64=0.10546875 f64_hex=0x1.b000000000000p-4 roundtrip_hex=0x1.b000000000000p-4
  - row=0 col=3 f64=-0.1650390625 bf16_roundtrip_f64=-0.1650390625 f64_hex=-0x1.5200000000000p-3 roundtrip_hex=-0x1.5200000000000p-3
  - row=0 col=4 f64=-0.142578125 bf16_roundtrip_f64=-0.142578125 f64_hex=-0x1.2400000000000p-3 roundtrip_hex=-0x1.2400000000000p-3
  - row=0 col=5 f64=0.0703125 bf16_roundtrip_f64=0.0703125 f64_hex=0x1.2000000000000p-4 roundtrip_hex=0x1.2000000000000p-4
  - row=0 col=6 f64=-0.03125 bf16_roundtrip_f64=-0.03125 f64_hex=-0x1.0000000000000p-5 roundtrip_hex=-0x1.0000000000000p-5
  - row=0 col=7 f64=0.15625 bf16_roundtrip_f64=0.15625 f64_hex=0x1.4000000000000p-3 roundtrip_hex=0x1.4000000000000p-3
- Bad case: row=87520 col=2647 original_f64=0.296875 perturbed_f64=0.29687500000000006 delta=5.551115123125783e-17; baseline_md5=298a21642bc50d6e0190e69598ae6b6b perturbed_md5=d807cb3ea83e55f7948acf2f78f9936f md5_moved=True different_reference_values=1 max_abs_reference_change=4.440892098500626e-16 command_rc=0 gate=PASS.
- Attempt history: attempt1 and attempt2 did not move the MD5; attempt3 stopped on a debug index error with rc=1; attempt4 did not move the MD5. The row-wise search found a moving candidate, and the final full rerun passed. Raw records for every attempt are banked.
- Phi4 provenance finding: zero changed elements means the checkpoint dequantized weights carry <=8 significand bits. The dtype story is legitimately dead; this is not a witness-defect branch.
- Scope: no engine change, GPU run, board, PR, or build. Scopes 0.
