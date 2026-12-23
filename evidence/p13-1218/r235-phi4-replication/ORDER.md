# R235 fixed phi4 execution order

DENOMINATOR_LABEL=GRADED_BOARD_PREFILL_PAIRED_R235; DECODE=FROZEN; INSTRUMENT=OFF; BUILD=REUSED; EXPECTED_ARMS=4; PER_ARM_BOUND_S=90; SESSION_HARD_STOP_S=180; SESSION_ABORT=FIRST_FAILED_ARM; MEMORY_FLOOR_BYTES=12000000000; OCCUPANT_SCOPE=TARGET_CARD_ONLY; ONE_CORRECTION_ROUND=ALLOWED.
FIXED_ORDER=warmup-control-phi4 (4 reps, 3 steady, DISCARDED), control-phi4 (22 reps, 21 steady), candidate-phi4 (22 reps, 21 steady), final-control-phi4 (22 reps, 21 steady). The warm-up and final control are printed separately and never averaged.
MANDATORY_GUARDS=reps_data parser with deliberate bad-case refusal; no-work dry run of all four resolved commands; target-card free-memory floor and device-scoped occupant stop; post-fault device snapshot and last three walls; every per-repetition wall, MAD, memory record, identity verdict, and logits digest printed.
NO_PERCENTAGE=ANCHOR_AND_80_LINE_NOT_RUN; ATTENTION_CLASS=NOT_RUN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
