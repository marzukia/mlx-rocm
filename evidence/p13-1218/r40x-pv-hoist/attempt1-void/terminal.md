# R40x attempt-1 void terminal

STATUS=VOID_AS_EXECUTED
CANDIDATE_HEAD=56856892078cb30c565cda49a132222479f40e09
BASE_PRESENCE=PASS
BUILD_GATES=PASS
BUILD_RC=0
INSTALLED_LIB_MD5=01fc70ed03dabca54b333821ebd0f839
ROCM_SYMBOL_COUNT=45634
EXCEPTION=BrokenPipeError [Errno 32]
FAILING_SITE=r40x_driver_base.log() stdout print after the R40X-BUILD-GATES PASS file write; the driver stdout pipe was closed by the interrupted launch.
TRACEBACK=NOT_CAPTURED_IN_ATTEMPT1
DEFECT_1=The exception handler recorded only the exception type and omitted traceback.format_exc(), file:line, and the failing call site.
DEFECT_2=session.env published candidate_wheel_md5=NOT_BUILT and phase=BUILD after the build gate had printed a real MD5; the state must use the gate value.
DEFECT_3=session.env published bitwise_pass=0 and bitwise_fail=11 although the sweep never ran; an unrun gate must publish NOT_RUN.
BITWISE=NOT_RUN
ROUTE=NOT_RUN
WALL_ROUNDS=NOT_RUN
ELAPSED_S=190
CAP_S=420
CAP_STOPPED=0
FAILED=1
RC=1
DECODE=FROZEN
RAW_EVIDENCE=logs/driver.log, logs/build.log, logs/configure.log, results/base-presence.json, results/build.env, results/session.env
