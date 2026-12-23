# R229 order

SOURCE=RULING 4340; RECORD_BASE=6859edfb329550d9986d534ab468a4b7cb25c854; PRODUCT_CHANGE=NONE; SAME_WHEELS=true.
CANDIDATE_WHEEL_MD5=82d33f114b1b6928af8b227ecdf72675; CANDIDATE_SOURCE_HEAD=37e2076cb0947f9a67c52fdf196bcda62aea7f23; CONTROL_WHEEL_MD5=637ff91e27b1ed966bec41335bd6e674; CONTROL_SOURCE_HEAD=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
INSTRUMENT=OFF; ONE_ARM_PER_PROCESS=true; REPS_PER_ARM=5; ROTATED_ROUNDS=2; HARD_STOP_S=90; EXPECTED_CARD_S_ABOUT=25.
ORDER=round 1 control then candidate; round 2 candidate then control. Each arm is a separate probe process. Every arm must complete all five reps, return rc=0 and valid output, and print all five per-repetition memory records. Otherwise the driver sets median_ms=NOT_RUN and refuses a paired wall.
MEMORY_PRINTS=per rep: cache_peak, evictions, non_cache_active_bytes, effective_cap, active_after_bytes, allocator_cache_after_bytes, resident_bytes, card_total_bytes, wall_ms, error. The driver also states the effective cap and card total when available.
WALL_RULER=paired harness wall difference, instrument OFF, both arms complete, medians, rotated rounds. The reported saving is the median of the two per-round control-minus-candidate differences; denominator is HARNESS_POPULATION_NOT_GRADED_BOARD.
BARS=saving >=8.9 ms/pass earns GRADED_SEVEN_FACE_RERUN; 4.6 <= saving <8.9 is REAL_BUT_SHORT_STACKED_WITH_ACCURACY_TRADE; 0 <= saving <4.6 is BRANCH_ITEM_CANDIDATE_A; slower-than-control or moved output is a defect. CANDIDATE_A is Q in registers, proposed local share 19712 B, no occupancy gain claimed. The graded seven-face board remains the only surface allowed a percentage against the 80 per cent line; this driver does not run it.
ATTENTION_CLASS=NOT_RUN; class attribution is suspended until the trace route works.
ZERO_CARD_FILE_ITEM=ZERO-CARD-ROCPROFV3.md records the supported executable path, version banner, exact flag form, and the unproven instrument state without claiming a repair.
LEDGER=R228 build 179 s (wheel 82d33f11), gated card 23.226 s across two attempts, no walls; evening card clock 987.351 s = 16 min 27 s. PR #14 remains unmoved at ff7bb258; decode frozen; anchors unchanged; vLLM untouched.
