# RULING 4291 combine-launch ledger

STATUS=SOURCE_AND_LOG_RECOMPUTE; SPEED_LABEL=UNATTRIBUTED; CARD=ZERO_FOR_THIS_LEDGER; NO_SPEED_SENTENCE.
SPLIT_LAUNCH_WORKGROUPS=496; SLOT_WAVEFRONTS=1,488 = 496 x 3; SPLIT_LAUNCHES_PER_ATTENTION_CALL=4; COMBINE_WORKGROUPS_PER_ATTENTION_CALL=23,472 = 978 x 24 x 1.
PADDED_QUERY_ROW_COVERAGE=23,808 = 1,488 x 16; this is coverage addressed by one launch, not an allocation.
STAGING_SCRATCH_LOG_BYTES=24,379,392; source=r187-r188-attention-candidate/ruling-4285/raw/logs/02-gqa.log:18; the staging scratch is reused across the four split launches.
PARTIAL_BUFFER_BYTES_CLOUDY_QUOTED=48,039,936; SOURCE_FORMULA_RECOMPUTE=48,070,656 = 1 x 4 x 24 x 978 x 128 x 4; DIFFERENCE=30,720; discrepancy flagged for Cloudy rather than silently corrected.
PARTIAL_METADATA_BYTES=751,104 = 1 x 4 x 24 x 978 x 2 x 4.
SPEED_DELTA_MS=17.4538; candidate=122.856547 ms; control=105.402775 ms; LABEL=UNATTRIBUTED; the combine launch has not been costed separately and no anchor percentage is published.
SCOPE=ledger=COMPLETE; card=ZERO; build=ZERO_FOR_THIS_LEDGER; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; board_relabel=NONE; vllm=UNTOUCHED.
