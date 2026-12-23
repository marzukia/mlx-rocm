# R236 seven-face paired execution order

DENOMINATOR_LABEL=GRADED_BOARD_PREFILL_PAIRED_R236; DECODE=FROZEN; INSTRUMENT=OFF; BUILD=REUSED; EXPECTED_ARMS=16; PER_ARM_BOUND_S=90; SESSION_HARD_STOP_S=360; SESSION_ABORT=FIRST_FAILED_ARM; MEMORY_FLOOR_BYTES=12000000000; OCCUPANT_SCOPE=TARGET_CARD_ONLY; STEADY_COUNT_RULE=FEWER_THAN_15_IS_UNVERIFIED; ONE_CORRECTION_ROUND=ALLOWED.
ORDER=discarded warmup-control-phi4 (4 reps, 3 steady), then all seven faces with candidate/control pairs at 22 reps and 21 steady, alternating candidate-first on odd faces and control-first on even faces, then closing-control-phi4 (22 reps, 21 steady) separately and never averaged.
MANDATORY_GUARDS=reps_data parser with deliberate bad-case refusal; no-work dry run of all sixteen resolved commands; target-card free-memory floor and device-scoped occupant stop; post-fault device snapshot and last three walls; every per-repetition wall, MAD, memory record, identity verdict, and logits digest printed.
NO_PERCENTAGE=ANCHOR_AND_80_LINE_NOT_RUN; ATTENTION_CLASS=NOT_RUN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
