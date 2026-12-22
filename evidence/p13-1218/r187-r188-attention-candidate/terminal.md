# R187/R188 attention candidate card

STATUS=FILE_ONLY_ATTENTION_CANDIDATE_CARD; BUILD=NOT_RUN; CARD=NONE; GPU_RUN=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.
CHANGE=REFERENCE_STYLE_16_ROW_X_4_HEAD_SLOT_PARTITION; SITES=mlx/backend/rocm/flash_attention_wmma.hip:983-1014 and :1167-1169; STATUS=PROPOSED_NOT_BUILT; IMPLEMENTATION=MLX_ROCM_REFERENCE_PARTITION=1; SPLIT_LAUNCHES=4; GRID=kv_heads*ceil(qL/16)*B.
GEOMETRY=reference_workgroups=496; ours_workgroups=384; reference_allocated_rows=31744; ours_allocated_rows=24576; allocated_row_delta=7168.
PREDICTION=34.325 - 10.222 = 24.103 ms/pass recovery; target attention share=10.222 ms/pass; STATUS=NOT_MEASURED; MODEL=REFERENCE_PARITY_NOT_OCCUPANCY_RATIO.
ACCEPTANCE_BYTE_EXACT_RULE=NOT_BYTE_EXACT_FOR_REFERENCE_STYLE_SPLIT_COMBINE; BYTE_EXACT_CONDITION=Preserve full D=128, K-loop bounds, online-softmax accumulation, P@V accumulation, and combine reduction order so the current output digest is unchanged.
ACCEPTANCE_OPTION_A_TOLERANCE=WORDS_EXPECTED_IDENTICAL; LOGITS_DELTAS_EXPECTED_NONZERO; STOP=Stop if words differ or the approved per-element delta gate fails.
ACCEPTANCE_OPTION_B_WIDENED_STORE=INCREASED_ALLOCATED_ROWS_AND_SCRATCH; BYTE_MODEL=7168*256=1835008 bytes per 256-byte row tensor; actual scratch and store traffic NOT_MEASURED
PRICE_UNDER_THIS_ORDER=0 attempts x 0 s; IF_AUTHORIZED=2 attempts x 6 s + 8 attempts x 4.5 s + 24 s process/capture = 72 s; HARD_STOP_S=120.
GATES=10 required gates in analysis.json; no untracked files at exit.
SCOPE=build=NOT_RUN; card=NONE; gpu_run=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.
NO_SPEED_SENTENCE; Cloudy computes every percentage.
