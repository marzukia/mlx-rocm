DESIGN_STAGE_BIT_EXACTNESS_DECLARATION=FIRST: score-math reassociation requires pinned token ids, pinned stream, pinned logits, identical top-10 values, and all-11 bitwise cases before identity or wall arms; no build is authorised by this read.
# R40u stack/overlap read

STATUS=R40U_FILE_ONLY_STACK_OVERLAP_READ; BUILD=NONE; GPU=NONE; CARD=NONE; PR_MERGE=NONE; VLLM=UNTOUCHED.
FRAGMENT_STRUCTURE_CEILING_MS=19.071113799999992; BASIS=MIXTURE; POPULATION=R22/R23 attention-class rows including fused, decode-path, and logsumexp work; source=evidence/p13-1218/r22-fragment-read/read.md and r23-r22-ruling/ruling.md:11.
FRAGMENT_REGION=PR tip flash_attention_wmma.hip:188-194, :272-285, :494-500; fragment declarations and instruction decomposition.
FRAGMENT_PRESENCE_AT_PR_TIP=WT:34 global/34 ROCm, frag_a:207 global/20 ROCm, frag_b_col:2, frag_b_row:2, frag_acc:10, rocwmma::mma_sync:6, load_matrix_sync:18 global/18 ROCm/10 in flash_attention_wmma.hip; scope=git grep -c -F at PR tip ff7bb258, global=mlx/, ROCm=mlx/backend/rocm/, kernel file=mlx/backend/rocm/flash_attention_wmma.hip.
DW64_ROUTE=measured attempt 9.448478 ms; POPULATION=PREFILL_WALL_ATTEMPT; candidate 49782295e401f0f9c8c5f781bae7672a0dc18115.
DW64_REGION=candidate flash_attention_wmma.hip:181-182, :240, :299, :635, :698, :712, :811-845; Q chunk staging, R159 smem, and launch route.
DW64_PRESENCE_AT_PR_TIP=BLOCK_DW:0, Q_CHUNKS:0, RETILE_LAYOUT:0, sdpa_flash_wmma_smem_r159:0, MLX_ROCM_R159:0, launch_r159:0, MLX_ROCM_RETILE_ATTENTION:0, launch_retile:0, sdpa_flash_wmma_smem_retile:0.
SHARED_REGION=Q_sh and load_matrix_sync plus the WMMA launch path; PR tip lines :178 and :274; candidate lines :182, :240, and :299; Q_sh:19 and load_matrix_sync:18 at PR tip.
CLASSIFICATION=OVERLAPPING.
REASONING=The fragment member changes fragment declarations and instruction decomposition; the dw64 route changes Q chunk staging, shared-memory sizing, and launch template. Both converge on the same Q_sh/load_matrix_sync and WMMA launch region. They are not mutually exclusive because no shared mandatory flag is required, but the shared inner-loop region prevents a clean independent stack.
NAIVE_SUM_CONTEXT=19.071113799999992 + 9.448478 = 28.519591799999993 ms; ask=25.63977 ms; excess=2.879821799999995 ms; naive sum reaches ask=True; valid combined ceiling=None under OVERLAPPING; LABEL=MIXTURE_PLUS_PREFILL_BASIS_VOID_AS_GATE_MATH; POPULATION=mixture-basis ceiling plus prefill-wall attempt and prefill-wall ask.
FALSIFIABLE_PREDICTION=If OVERLAPPING is correct, a future authorised combined candidate will measure below 28.519591799999993 ms while preserving all output pins; a measured gain at or above that sum with identical pins would falsify the overlap classification and support STACKABLE; this prediction is source-classification context only because the sum is MIXTURE_PLUS_PREFILL_BASIS_VOID_AS_GATE_MATH.
SOURCES=evidence/p13-1218/r22-fragment-read/read.md; evidence/p13-1218/r23-r22-ruling/ruling.md; evidence/p13-1218/r40r-paired-2x2/PROVENANCE.md; PR tip and R40r candidate flash_attention_wmma.hip.
