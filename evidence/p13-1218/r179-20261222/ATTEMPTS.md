# R179 instrument attempts

Attempt 1 used a partial rocprofv3 installation and produced no kernel CSV. Attempt 2 used the same partial installation without an include filter and also produced no kernel CSV. Both attempts completed four arms with rc=0 and are retained as instrument history, not as wall evidence.

The valid attempt used the full ROCm installation at <MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3. Its four arms completed in 21 s with cap_s=300 and cap_stopped=0. The matching banked profiled reference is the output gate. The earlier unprofiled reference is retained beside it to make the profiler checksum effect auditable.

Total GPU session time across the three attempts is 56 s. TIMED_RUNS_COMPLETED=12 REQUESTED=4. Cloudy stop order received=2026-12-22T12:31:28Z; no run was started after that order and no cap was raised. Build=NOT_RUN and decode=FROZEN throughout.
