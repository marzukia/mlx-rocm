# R179 machine time

Cloudy stop order received=2026-12-22T12:31:28Z. No GPU run was started after that order. No cap was raised. decode=FROZEN build=NOT_RUN.

Attempt 1 START=2026-12-22T12:27:38Z DONE=2026-12-22T12:27:56Z elapsed_s=18 cap_s=300 cap_stopped=0; profiler instrument attempt, no kernel CSV.
Attempt 2 START=2026-12-22T12:28:43Z DONE=2026-12-22T12:29:00Z elapsed_s=17 cap_s=300 cap_stopped=0; profiler instrument attempt, no kernel CSV.
Valid attempt START=2026-12-22T12:29:39Z DONE=2026-12-22T12:30:00Z elapsed_s=21 cap_s=300 cap_stopped=0; four complete arms and four kernel CSV files.

Total GPU session elapsed=56 s. First START to final DONE wall clock=142 s. Final valid session elapsed=21 s. TIMED_RUNS_COMPLETED=12 REQUESTED=4. The count includes the two instrument attempts; only the valid attempt feeds the wall gate. Per-arm START/DONE stamps and elapsed seconds are in RUN-TIMES.csv. Analysis, scrub, publication, and fresh-clone verification are outside GPU session elapsed.
