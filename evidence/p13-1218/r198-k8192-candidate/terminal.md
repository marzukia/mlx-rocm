# R198 terminal

STATUS=FILE_ONLY_CANDIDATE_CARD_PRE_REGISTERED; CARD=NONE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; DECODE=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
SHAPE=M=3072; N=978; K=8192.
OUR_ROUTE=qmm.hip:788-829,3993-4058,4105-4110,4605-4617,1529-1577; hipblaslt_gemm.cpp:580-655,765-1035,985-1005,1131-1156,1165-1177,1250-1264.
CURRENT_ALGORITHM_EVIDENCE=R191 bank: 155 K=8192 decisions; pipe=154; pin_first=1; algorithm=1ea80100000000000000000000000000; ws_needed=0; ws_granted=0; allocation_failure=false.
REFERENCE_K_LOOP=batch_independent=true; source=reference/mmq.cuh:969-1009 and reference/mmq.cu:255-275; reference_head=9ad28c31f576d14d681ab4880dea4d61ad112af1; leg1_reference_commit=f10ff3b6aa41c29f3364f78391656225113374af.
CANDIDATE_CHANGE=PROPOSED_MLX_ROCM_HIPBLASLT_K_SPLIT=4 at hipblaslt_gemm.cpp:1035; status=PROPOSED_NEW_SINGLE_PARAMETER_NOT_PRESENT_TODAY; existing_pin_off_screen=MLX_ROCM_DEQUANT_F32_PIN=0.
BYTE_EXACT_PREDICTION=NOT_BYTE_EXACT_FOR_A_TRUE_K_SPLIT; pure_output_tile_only_control_could_be_exact=true; still_reorders=K-split partial sums, fixup reduction, and bfloat16 store rounding.
OPTION_A_PREDICTED_RECOVERY_RANGE_MS_PER_PASS=6.02314625..10.9473725625; status=NOT_MEASURED_PREDICTION_ONLY; upper_bound_fixup_overhead=excluded.
OPTION_B_ADDITIONAL_STORE_BYTES_PER_PASS=6008832; OPTION_B_STORE_PLUS_ONE_READ_DELTA_BYTES_PER_PASS=12017664; direction=INCREASED_MEMORY_AND_TRAFFIC.
ACCEPTANCE_GATES=same-wheel flag-off control; rotated arm order; score screen before profiled legs; per-run files/manifest/digests; token identity=978; words identical or per-element bfloat16-step delta; route proof; payload floor; analyzer firing; no speed sentence.
PRICE=score_screen_2_runs_approx_12s; full_rotated_card_8_runs_approx_60s; hard_stop_120s; card_spent_under_R198=0s.
STOP_ON=byte-exact failure before profiled legs; words/delta gate failure; unchanged algorithm identity; token/payload/analyzer/manifest/digest failure; any run failure; 120 s hard stop; operator has not selected an option.
NO_SPEED_SENTENCE=true.

Option A basis: lower bound is the R189 reference-native retune arithmetic 20.81784475-14.7946985=6.02314625 ms/pass; upper bound is the R191 ideal four-way incremental-K split before fixup overhead. Option B prices only the named output store: 3072*978 elements, bf16=6008832 B, float32=12017664 B, additional store=6008832 B per pass; one additional read makes the store+read delta 12017664 B. These are predictions, not measurements.
