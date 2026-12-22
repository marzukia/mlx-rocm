# R195 dtype and reference exactness record

STATUS=FILE_ONLY_SOURCE_READ_COMPLETE; REFERENCE_EXACTNESS=BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS
SCOPE=card=NONE build=NOT_RUN gpu_run=NOT_RUN pr=NONE merge=NONE speed_sentence=NONE
ANALYZER=scripts/r195_analyze.py; RUN_RC=0

## 1. Engine dtype at file:line

ATTENTION_PATH=mlx/backend/rocm/flash_attention_wmma.hip
ATTENTION_ACCUMULATION=float32 at :210, :287, :469; the WMMA fragments use float and the score accumulators are updated at :312 and :514.
ATTENTION_SCORE_STORE=float32 at :203, :1053, :321, :527; S_global is a float pointer and the scratch allocation is float32.
ATTENTION_OUTPUT_ROUNDING=static_cast<T> at :697; the bf16 launch rounds P to bf16 before the P@V stage at :684-697.
ATTENTION_VERDICT=compute float32 and round at store; not bfloat16 throughout.

PROJECTION_WMMA_PATH=mlx/backend/rocm/quantized/qmm_wmma_kernel.hip
PROJECTION_ACCUMULATION=float32 at :70 and :200; accumulator fragments are declared at :73 and :203 and updated at :149 and :244.
PROJECTION_SCORE_STORE=float32 shared sC at :67 and :197; WMMA stores are at :158 and :253.
PROJECTION_OUTPUT_ROUNDING=static_cast<T>(sC) at :164 and :259; the bf16 launch is selected at mlx/backend/rocm/quantized/qmm.hip:4253.
PROJECTION_HIPBLASLT_PATH=mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:575 uses HIP_R_32F and :793 uses HIPBLAS_COMPUTE_32F; the explicit bf16 caller and data hint are at mlx/backend/rocm/quantized/qmm.hip:1685 and :1691.
PROJECTION_VERDICT=float32 accumulation with dtype rounding at store; not bfloat16 throughout.

OVERALL=NOT_BF16_THROUGHOUT; FLOAT32_ACCUMULATION_WITH_DTYPE_ROUNDING_AT_STORE.

## 2. Reference self-exactness from the named banks

REFERENCE_STATUS=BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS
REFERENCE_BYTE_EXACT_AGAINST_ITSELF=NOT_ESTABLISHED
BLOCKING_ARTIFACT=REFERENCE_SCORE_ARRAY_NOT_BANKED

R184a_BLOCKING_EVIDENCE=results/01-reference-profiled.json contains timing records only; scripts/r184a_reference_client.py:18-35 reads the response but writes only timing records.
R146_BLOCKING_EVIDENCE=scripts/r146_client.py:21-51 reads the response but writes only timing records; scripts/r146_anchor_form.py:11-36 extracts only prompt timing; attempt2/raw/anchor-form/result.json contains no score array.
ARRAY_CENSUS=R184a reference_array_files=0; its three .npy files are named ours and were not substituted. R146 reference_array_files=0.
FORM_PASS_SIZE_EVIDENCE=R184a prompt_only_max_tokens_0 has n_batch=1024 and n_ubatch=1024 in its server log; R146 prompt_only_max_tokens_1 and generation_attached_cli_n512_threads8 have n_batch=2048 and n_ubatch=512 in their logs.

PAIR=R184a_reference__R146_profiled STATUS=BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS CHANGED_ELEMENT_COUNT=NOT_COMPUTABLE MAX_ABS_DELTA=NOT_COMPUTABLE PER_ELEMENT_ROUNDING_STEP_DISTRIBUTION=NOT_COMPUTABLE
PAIR=R146_profiled__R146_anchor_form STATUS=BLOCKED_MISSING_REFERENCE_SCORE_ARRAYS CHANGED_ELEMENT_COUNT=NOT_COMPUTABLE MAX_ABS_DELTA=NOT_COMPUTABLE PER_ELEMENT_ROUNDING_STEP_DISTRIBUTION=NOT_COMPUTABLE
CHECKSUM_METADATA_ONLY=the banked profiled and unprofiled reference hashes differ; they do not supply the missing score arrays or element metrics. See analysis.json for the values.

REFERENCE_VERDICT=the named banks do not prove that the reference is byte-exact against itself. A reference score-array capture is required for the requested element comparison. No new run was made under this file-only order.
