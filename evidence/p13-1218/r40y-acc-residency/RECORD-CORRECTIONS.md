# R40y ruling and record corrections

Cloudy ruled attempt 1 `VOID` and attempt 2 `R40Y_OCCUPANCY_ADMISSION_FAIL`; the accumulator-residency member is closed on its own criterion, was never wall-measured, and remains a branch item rather than a PR.

## Four ordered fixes

- File counts were recomputed after finalization: attempt 1 is 17 files and attempt 2 is 22 files, including `FILE-COUNT.txt`, `MANIFEST.md`, and `MD5SUMS`.
- The finalizer now uses the session's last pre-finalizer artifact mtime and labels the repair post hoc; it never substitutes its own clock. Attempt 1 is 101.822850697 s, not 333 s.
- The earlier `<HOME>/r40y-acc-session` is marked `LAUNCHER_DRY_START=1`; its artifact window is 9.979512 s, with `build_rc=127`, `candidate_wheel_md5=MISSING`, and `rocm_symbol_count=0`. Its build log says `timeout: failed to execute process: No such file or directory (os error 2)`.
- Attempt-2 mtimes prove a 160.339352880 s session window and a 0.000075082 s finalizer gap; the 160 s record is therefore the real session window, not finalizer overhead.

## Counter availability

The counters route is `UNAVAILABLE-ON-THIS-GPU`. The source is `evidence/p13-1218/r160-occupancy/metrics.txt` at ROCm 7.14.0: three occupancy counters only, each `SPM Not Supported`, with no byte, DRAM, or L2 metric. Cloudy denied the install on that evidence.
