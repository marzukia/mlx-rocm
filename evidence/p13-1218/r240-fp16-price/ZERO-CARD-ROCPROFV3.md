# Zero-card rocprofv3 file item

STATUS=ZERO_CARD; CSV_FILES=0; CLASS_ATTRIBUTION=UNAVAILABLE; INSTRUMENT_REPAIR=NOT_RUN; MACHINE_TIME_FOR_REPAIR=NOT_ALLOCATED.
SUPPORTED_PATH=<HOME>/r94-rocm/core-7.14/bin/rocprofv3. The executable exists and its --help output identifies rocprofv3 usage, --kernel-trace [BOOL], -d OUTPUT_DIRECTORY, and -f with csv/json/pftrace/otf2/rocpd as supported formats.
VERSION_BANNER=version 1.3.2; git_revision 2b22ab0195cc1461cd9abf3b969e9dd7c10af350; library_arch x86_64-unknown-linux-gnu; system_name Linux; compiler_id Clang; compiler_version 23.0.0; rocm_version 7.14.0.
EXACT_R228_FLAG_FORM=rocprofv3 --kernel-trace -d <trace-directory> -f csv -- <probe-command>. The kernel-trace option was supplied as a bare BOOL flag, without an explicit true or false argument.
OBSERVED=the profiler logs contain tool initialization, output generation, and tool finalization messages, plus "Secondary CUID not available: AMDCUID support not enabled." No CSV file exists in any profiled trace directory; an independent file listing also found no CSV. The probe itself completed its output gate in the candidate presence screen, so zero CSV is not evidence of zero model work.
CONCLUSION=the supported executable and flag names are present, but this invocation produced no kernel-dispatch CSV. The bare BOOL flag form is the exact defect candidate to test separately; the cause is not claimed as proven by the banner alone. Repairing the trace route requires a separate profiler run and machine-time allocation. Until then, class-level attribution stays declared unavailable rather than being silently skipped or replaced by a wall-derived class claim.
EVIDENCE=R228 attempt logs under the preserved R228 evidence bank and the rocprofv3 --help/--version output captured for this note.
R230_STATUS=ACCEPTED_AS_WRITTEN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; REPAIR_REMAINS_UNFUNDED_WHILE_A_BIGGER_LEVER_IS_LIVE.
R231_STATUS=ACCEPTED_AS_WRITTEN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R232_STATUS=EXECUTED_PENDING_RULING; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R233_STATUS=STOPPED_AFTER_ONE_CORRECTION_ROUND; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R234_STATUS=STOP_FOREIGN_OCCUPANT; GRADED_VERDICT=NOT_RUN; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R235_STATUS=EXECUTED_PENDING_RULING; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R236_STATUS=EXECUTED_PENDING_RULING; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R237_STATUS=STOPPED_GATE_FAIL; CORRECTION_ROUNDS=1; THIRD_ATTEMPT=NONE; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R238_STATUS=COMPLETE_PENDING_RULING; SCREENING_CLASS=B_ABOUT_TWO_MS_UNCONFIRMED; NO_THIRD_ROUND=true; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R239_STATUS=COMPLETE_PENDING_RULING; SCREENING_CLASS=A_MEASURED_LIVE; OUTLIER_COUNTS=ZERO_ALL_ARMS; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.

R240_STATUS=COMPLETE_PENDING_RULING; SCREENING_CLASS=C_UNRESOLVED; SPEED_SENTENCE_ALLOWED=false; OUTLIER_COUNTS=ZERO_ALL_ARMS; CLASS_ATTRIBUTION=DECLARED_UNAVAILABLE; NO_INSTRUMENT_REPAIR_FUNDED.
