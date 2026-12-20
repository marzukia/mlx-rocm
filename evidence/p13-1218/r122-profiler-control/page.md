# R122 profiler-null gap and row-count runner control

STATUS: R122_CONTROL_BANKED; PROFILER_NULL_GAP_OPEN; ZERO_CARD; NO_PROFILED_ARM_RAN.
R121 attempt8 stopped at the identity gate before any timed or profiled arm. The profiler-null result is therefore a measurement gap, not a profiler PASS.

PROFILER_NULL: trace_file_count=0; actual_vgpr=UNAVAILABLE; profiler_lds=UNAVAILABLE; untouched_class_ratios=UNAVAILABLE. The device-query layout fields remain available separately: control dynamic_smem=32768 B and blocks_per_CU=2; candidate dynamic_smem=12288 B and blocks_per_CU=5. Those fields do not replace profiler VGPR/LDS evidence.

ROW_COUNT_CONTROL: `runner-control.sh` is the tracked copy of the R121 runner control. Its profiler preflight prints the resolved profiler path, profiler MD5, and support banner. After each profiled arm it counts data rows in `trace/gpu-host/*_kernel_trace.csv` and prints `R121-PROFILER-ROW-COUNT run=... rows=...`. A zero row count sets the session failure flag, prints `R121-PROFILER-NULL run=... reason=zero_rows`, and returns a nonzero arm status. The control also records the requested LDS and device-query occupancy alongside the profiler metrics.

GATE_STATUS: NOT_EXECUTED in R121 because the identity gate failed first. No profiler path, MD5, support banner, or output row count from a completed R121 profiled arm is claimed. The next profiled arm must print all four fields itself and abort on zero rows before any profiler metric or speed sentence is used.

ACCEPTANCE_ORDER: fresh venv and dist-info assertion; build provenance and load smoke; identical token stream and logits max_abs <= 1e-3 against the same-wheel flag-off control; only then paired unprofiled and profiled sessions. The R124 wall bar remains at least 6 ms in both sessions with sign agreement, and no wall number is priced while identity fails.

R122-SESSION-DONE failed=0 card_minutes=0
