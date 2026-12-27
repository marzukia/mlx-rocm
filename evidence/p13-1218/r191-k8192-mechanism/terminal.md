# R191 terminal

STATUS=FILE_ONLY_SOURCE_PREDICTION_NOT_MEASURED; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; DECODE=FROZEN; CARD=NONE; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED.
ANALYZER=scripts/r191_analyze.py; RUN_RC=0; SOURCE_EVIDENCE=12/12 verified; K8192_DECISIONS=155 (pipe=154, pin_first=1).
WORKSPACE=selected_algo=1ea80100000000000000000000000000; ws_needed=0; ws_granted=0; ws_ptr=null; allocation_failure=false; k_split_reachability=UNPROVEN_NO_EXPLICIT_K_SPLIT_SELECTOR.
REFERENCE_CONFIG=I=128; J=128; threads=256; occupancy=2; K_vram=256; stream_k=false; fallback=false; source=reference/config/mmq-config-rdna4.cuh:90.
SHAPE=M=3072; N=978; K=8192; ntj=8; nti=24; workgroups=192; trace_grid=256x192x1; trace_workgroup=32x8x1; k_chunks=32; k_chunks_at_K_3072=12; additional_chunks=20.
PREDICTION_1=R191-PREDICTION-1 NOT_MEASURED; tile/split recovery_ms_per_pass=6.02314625; arithmetic=20.81784475-14.7946985.
PREDICTION_2=R191-PREDICTION-2 NOT_MEASURED; ideal_four_way_recovery_ms_per_pass=10.9473725625; ideal_new_ms_per_pass=9.8704721875; fixup_budget_to_reference_ms_per_pass=4.9242263125; model=incremental-K delta split four ways with zero fixup overhead.
NO_SPEED_SENTENCE; no build, card, PR, merge, board relabel, or anchor change.
