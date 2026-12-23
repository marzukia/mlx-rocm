# R233 driver defect and proposed correction

ATTEMPT_2_RC=0; RAW_COMPLETE=true; RAW_VALID=true; RAW_REPETITIONS=10; IDENTITY=MATCH; DRIVER_COMPLETE_ARM=false; DRIVER_MEDIAN=NOT_RUN.
DEFECT=memory_summary required generated_token_ids in printed R70-REP records. The probe omits generated_token_ids from those printed lines but includes them in result reps, so memory_fields_present=false despite all ten records being present.
EVIDENCE=attempt2/control-phi4-drift-before.log and attempt2/control-phi4-drift-before/phi4-mini-unprofiled.json. The raw result reps contain generated_token_ids; the printed R70-REP line does not.
RAW_PROBE_DIAGNOSTIC_NOT_ARM_MEDIAN=162.09793300367892 ms with steady n=9. The driver correctly refused to promote an incomplete arm to a median.
PROPOSED_FIX=use reps_data as the memory-record source and emit per-repetition ids from that source. This is a driver parser correction, not a wheel, gate, memory-limit, or product change. NOT_APPLIED_BECAUSE_THE_ONE_CORRECTION_ROUND_WAS_EXHAUSTED; NO_THIRD_RUN_WITHOUT_A_NEW_RULING.
