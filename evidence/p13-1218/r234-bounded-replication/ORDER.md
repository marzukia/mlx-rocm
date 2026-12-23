# R234 bounded execution order

DENOMINATOR_LABEL=GRADED_BOARD_PREFILL_PAIRED_R234; DECODE=FROZEN; INSTRUMENT=OFF; BUILD=REUSED; EXPECTED_ARMS=10; REPS_PER_ARM=10; STEADY_REPS_REQUIRED=9; PER_ARM_BOUND_S=90; SESSION_HARD_STOP_S=240; SESSION_ABORT=SECOND_FAILED_ARM; MEMORY_FLOOR_BYTES=12000000000; ONE_CORRECTION_ROUND=ALLOWED.
FACES=phi4-mini, mistral-7b, llama31-8b, gemma-4-e4b. Pair order alternates candidate-first and control-first. Extra phi4 controls run before the candidate and as the final arm; the base phi4 control remains immediately after the candidate. The three control medians are separate and never averaged.
MANDATORY_GUARDS=reps_data parser with deliberate bad-case refusal; no-work dry run of all ten resolved commands; per-arm device snapshot and foreign-occupant stop; post-fault device snapshot and last three walls; all per-repetition walls printed.
NO_PERCENTAGE=ANCHOR_AND_80_LINE_NOT_RUN; ATTENTION_CLASS=NOT_RUN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED.
