# R39 reference trace read

Cloudy's 13:11Z R39 item is file-only. No new reference-profiled run was started.

- The banked `epref-a1` logs are MLX-engine logs with `[gemm-decide]` lines and wheel MD5 `7d405d81a21a00659cf1dc50689459d8`; they are not llama.cpp reference-server kernel traces. They contain no profiler CSV or per-launch kernel-rate table for the requested 978 and 420 reference arms.
- The R35a banks contain llama.cpp prompt and timing logs. A direct scan found zero `KERNEL_DISPATCH` rows and zero `rocprof` markers in those arm logs.
- The available profiler CSVs are MLX traces: R24 has 19,815 `KERNEL_DISPATCH` rows, R33 attempt 1 has 58,348, and R33 attempt 2 has 58,319. They cannot supply the reference server's own kernel composition.
- `profiler-usability.md` proves that the bundled `rocprofv3` route works on this GPU when TMPDIR is on the root filesystem. That proves the route, not the existence of an already-banked reference trace.
- Finding: already-banked traces do not contain the requested reference kernel composition. A new reference-profiled run requires Cloudy's GO. No reference profile, engine change, PR, anchor change, or percentage claim was made.
- R39b status: queued. Cloudy's 13:19Z ruling keeps R39b pending both Cloudy's GO and the operator's GO. No reference profile was started.
