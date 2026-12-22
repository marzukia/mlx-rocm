# R197 RULING 4274 leg-2 terminal

STATUS=R197_ANALYSIS_COMPLETE; VERDICT=CONFIG_VS_CONFIG_INSTRUMENT_FINDING; COMPARISON=CONFIG_VS_CONFIG; RUNS=2/2.
CARD_ATTEMPT_ELAPSED_S=21.250858; TOTAL_INCLUDING_PRIOR_S=31.697095; HARD_STOP_S=180.
GATE_TOKEN_IDENTITY=PASS; PROMPT_N=978 each; REQUEST_ID_SEQUENCE_SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da.
GATE_NO_CACHE=PASS; TWO_DISTINCT_SERVER_PROCESSES=true.
GATE_PAYLOAD_FLOOR=NOT_LIMITED; GATE_ANALYZER_FIRING=PASS.
GATE_SOURCE_BANK=PASS; REFERENCE_COMMIT=f10ff3b6aa41c29f3364f78391656225113374af.
RUN=C4; ROWS_PER_UBATCH=4; FULL_UBATCHES=244; LAST_UBATCH_ROWS=2; SERVER_UBATCH_COUNT=245; MOVED_VARIABLE_GATE=True.
RUN=C4; NCOLS1=4; NCOLS2=4; NCOLS=16; NBATCH_FA=32; ITER_K_AT_FULL_PROMPT=32; KERNEL_FAMILY=MMA_F16; KERNEL_IDENTITY=void flash_attn_ext_f16<128, 128, 4, 4, false, false, false, (ggml_type)1, (ggml_type)1>(HIP_vector_type<float, 2u> const*, char const*, char const*, __half const*, float const*, int const*, int const*, float*, HIP_vector_type<float, 2u>*, float, float, float, float, unsigned int, float, int, HIP_vector_type<unsigned int, 3u>, int, int, int, int, int, int, int, int, int, int, int, long, int, int, long, int, int, int, int, long, long, fattn_bias_indexed).
RUN=C8; ROWS_PER_UBATCH=8; FULL_UBATCHES=122; LAST_UBATCH_ROWS=2; SERVER_UBATCH_COUNT=123; MOVED_VARIABLE_GATE=True.
RUN=C8; NCOLS1=8; NCOLS2=4; NCOLS=32; NBATCH_FA=64; ITER_K_AT_FULL_PROMPT=16; KERNEL_FAMILY=MMA_F16; KERNEL_IDENTITY=void flash_attn_ext_f16<128, 128, 8, 4, false, false, false, (ggml_type)1, (ggml_type)1>(HIP_vector_type<float, 2u> const*, char const*, char const*, __half const*, float const*, int const*, int const*, float*, HIP_vector_type<float, 2u>*, float, float, float, float, unsigned int, float, int, HIP_vector_type<unsigned int, 3u>, int, int, int, int, int, int, int, int, int, int, int, long, int, int, long, int, int, int, int, long, long, fattn_bias_indexed).
GENERATED_IDS C4=[976]; C8=[976].
PAIR=C4__C8; CHANGED_ELEMENT_COUNT=200064/200064; MAX_ABS_DELTA=0.5838336944580078; MEAN_ABS_DELTA=0.1095179694413338; WORST_ELEMENT={'token_id': 22478, 'control': -28.709888458251953, 'candidate': -29.29372215270996, 'abs_delta': 0.5838336944580078}.
KERNEL_IDENTITY_CHANGED=true; READ_VARIABLE_MOVED=FIRED; READ_SCORE_MOVED=FIRED; READ_POSTURE=NO_VERDICT_ON_POSTURE.
SCOPE=build=NOT_RUN; gpu_run=REFERENCE_ONLY; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.
NO_SPEED_SENTENCE.
