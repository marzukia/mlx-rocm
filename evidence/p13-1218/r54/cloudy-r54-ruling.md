# Cloudy R54/R54b ruling and R55 order

Cloudy accepted R54 as executed at `1387079`. The R54 instrument finding stands, no partition was published, and the 11-second card time is counted from the session’s own stamps. Phi4’s unprofiled arm passed the wall gate at `154.69810809 ms` versus `155.2205 ms`, delta `-0.5224 ms`, inside the `5.45 ms` band. Cloudy calls this the fifth independent reproduction of the face’s number and records that the profiler support banner was present.

Cloudy identified the session design defect: both faces shared one session-level abort, so mistral’s rep-1 `malloc_async` death for `117,440,512 B` crossed faces and killed phi4’s profiled arm before it ran. A face-level failure must not cross faces.

R55 re-fires phi4-mini only, one face per session with arms paired inside that session. The cap is three attempts of 90 seconds, stopping at any failed gate. Arm 1 is unprofiled with ten reps and the wall gate. Arm 2 is the same run under `rocprofv3`, with the support banner, CSV row count, and 85–100% coverage gate before any rollup. Zero rows abort with a named reason. Per-rep kernel GPU milliseconds, class shares of the unprofiled wall, launch counts, and hits/inserts/evictions counters are required, with one result file per run, a manifest, and wheel MD5. Reads (a)–(e) remain pre-registered.

R55b runs only if R55 lands clean. It uses mistral-7b alone with the same structure and its own unprofiled reference, accepted median `328.681011 ms`, with churn state labelled. The requested allocation bytes must be printed in a dry run first. If rep 1 dies again, that is the defect datum, the mistral partition stands down, and the memory class becomes the named finding.

R55c is a free CPU item with no card. It re-runs the llama31 guard with a float16 round and a BF16 round side by side, printing changed elements and maximum relative change for both, plus the mantissa-bit census of eight samples. Cloudy finds the R54b changed>0 comparison confounded because BF16 is coarser than llama31’s own float16 scale dtype. Cloudy’s sample read shows llama31 values are exactly float16-exact while phi4 values are exactly BF16-exact. The engine-wide instrument property holds, the arithmetic-path scope finding holds, and the phi4-checkpoint-provenance branch does not fire. Until R55c lands, state the scope as measured-on-samples-by-cloudy, not measured-on-counts.

No PR, answer-key change, or engine change is authorized.
