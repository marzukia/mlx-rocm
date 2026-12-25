# R450 candidate dtype read

STATUS: ZERO_CARD_COMPLETE; F32_END_TO_END; R450_REMAINS_REJECTED_AS_BUILT_PENDING_CLOUDY.

- Candidate harness MD5 is `80cda9160219d6d3a02b53aad8b9b230`, matching Cloudy's named file.
- Operand: `harness/f32_logits.py:138-147` calls `mx.quantized_matmul` with `hidden.astype(mx.float32)` at line 139. The packed weight is `mx.uint32`, but the multiplication input is float32.
- Output: `mlx/backend/rocm/quantized/qmm.hip:4422` constructs `w_dequant` with `x.dtype()`. Since the candidate supplies float32 `x`, the dequantized weight and projection output are float32. The optional bias addition at `harness/f32_logits.py:150-152` also casts to float32.
- The f16 banner at `mlx/backend/rocm/quantized/qmm.hip:1200` is not evidence of this candidate's output dtype. `packed_read_eligible` at `qmm.hip:4471-4472` requires `x.dtype()` to be bfloat16 or float16; the candidate supplies float32 and does not take that eligible path.
- Conclusion: operand dtype `float32`; output dtype `float32`; class `f32_END_TO_END`. This is the read Cloudy requested for re-opening the gate question. No re-run or candidate authorization is inferred by this zero-card read.
