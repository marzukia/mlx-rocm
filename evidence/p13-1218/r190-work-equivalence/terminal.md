# R190 terminal

STATUS=FILE_ONLY_WORK_EQUIVALENCE_ANALYSIS; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; DECODE=FROZEN; CARD=NONE; PR=NOT_RUN; MERGE=NOT_RUN; VLLM=UNTOUCHED.
ANALYZER=scripts/r190_analyze.py; RUN_RC=0; SOURCE_EVIDENCE=12/12 verified.
LOGICAL_JOB_MATCH=true; IMPLEMENTATION_WORK_EQUIVALENT=false; DURATION_RATIO_WORK_NORMALIZED=false.
ORDERED_SHAPE=977 rows; valid_output_rows=23448; reference_allocated_slots=31744; ours_allocated_rows=24576; kv_tile=64; full_k_blocks=16; max_kv=977.
BANKED_PROBE_SHAPE=978 rows; valid_output_rows=23472; reference_allocated_slots=31744; ours_allocated_rows=24576; full_k_blocks=16; max_kv=978.
GEOMETRY=reference_workgroups=496; ours_workgroups=384; workgroup_threads=128; reference_launched_threads=63488; ours_launched_threads=49152; unit=rocprof work-items divided by workgroup sizes.
OUTSIDE_REFERENCE=tile=64; combine=64; main=0; total_attention_like=128; unclassified=0.
OUTSIDE_OURS=vector=288; logsumexp=9; main_outside=63 (groups 31 and 32); total_attention_like=360; unclassified=0.
WINDOW_RULE=charge or exclude reference tile+combine and ours vector+logsumexp+two outside WMMA groups symmetrically before any work-normalized ratio.
NO_SPEED_SENTENCE; no build, card, PR, merge, board relabel, or anchor change.
