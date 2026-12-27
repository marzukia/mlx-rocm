# R171 profile gate

BANKED COMMAND: `r161-kernel-read/scripts/r161_profile.sh:54` uses `"$PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-include-regex kernel_sdpa_flash_wmma --kernel-trace -d "$ROOT/trace" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw" unprofiled`.

R171 USES THE SAME rocprofv3 1.3.2 FORM: `--kernel-trace -d TRACE_DIR -f csv -- COMMAND`. The attention-only PMC/include options are not required for the matrix trace; the matrix runner may omit them so `qmm_wmma_dense_kernel` rows are collected.

IMMEDIATE GATE: `r171_profile_gate.sh` prints `R171-PROFILE-ROW-COUNT rows=N rc=R` after the profiler returns. `rows=0` prints `R171-PROFILE-ABORT reason=ZERO_TRACE_ROWS` and exits 3 before any analysis step. A nonzero profiler rc also aborts with its named reason.
