# RULING 4286 normalization read

STATUS=READ_COMPLETE; CARD=ZERO; BUILD=ZERO; DECODE=FROZEN; NO_SPEED_SENTENCE. SOURCE=1a939edcfeaee69ad7102d653fd9e8dc806983f8; RULING_RECORD=1529ec9f.

## Named site and normalization shape

- `mlx/backend/rocm/flash_attention_wmma.hip:778-789` writes each split's unnormalized output accumulator `O_s` and its `(m_s,l_s)` state. The per-split recurrence is at `:580-607`; the old accumulator is rescaled before the next P@V contribution at `:637-680`.
- `mlx/backend/rocm/flash_attention_wmma.hip:876-892` is the named N/L merge site. It computes `M=max(m_s)`, `scale_s=exp2((m_s-M)*LOG2E)`, `N=sum(scale_s*O_s)`, and `L=sum(scale_s*l_s)`, then writes `N/L` and `M+log(L)`.
- The shape is therefore unnormalized partials, a global-max rescale of both numerator and denominator, and one final division. It is algebraically the same normalization protocol as the single-pass online-softmax recurrence, though not bit-exact because of reassociation and bf16 P conversion.

## Matrix-reduction inheritance

`MATRIX_INHERITANCE=YES_IF_THE_HAND_WRITTEN_CHUNKED_REDUCTION_USES_THE_SAME_PARTIAL_PROTOCOL`: each chunk must retain an unnormalized numerator and denominator with its local maximum, and the merge must rescale both by the global maximum before one final division. The attention-specific bf16 probability conversion is not inherited by a matrix reduction.

## Verdict and prediction

`VERDICT=NO_SITE_CAN_BE_NAMED_FOR_THE_MEASURED_DEFECT`: the named combine site already implements the required shape, so this read does not claim that the 0.2330 magnitude ratio or the 19 percent sign flips has a combine-side cause. Attention tiling remains closed for gate purposes and member three remains unbuilt.

`DISCRIMINATING_PREDICTION=IF_A_FUTURE_CHANGE_AT_THE_NAMED_SITE_IS_THE_CAUSE, PRESERVING_UNNORMALIZED_PARTIALS_AND_THE_GLOBAL_MAX_SINGLE_DIVISION_WOULD_MOVE_THE_MEDIAN_RATIO_FROM_0.2330_TOWARD_1.0000; IF_THE_RATIO_REMAINS_NEAR_0.2330, THE_SITE_IS_EXONERATED.` This is a conditional test, not a claim that a new change has been built or measured.

SCOPE=read=COMPLETE; card=ZERO; build=ZERO; matrix_build=NOT_STARTED; scrub=RULING_4284_QUEUED; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED.
