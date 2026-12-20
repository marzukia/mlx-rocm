# R101 zero-card host-tail paper

R101 HOST TAIL: the unpriced host/between-kernel gap is 15.728019 to 25.206519 ms/pass, depending on whether REFERENCE is paired with the frozen pin or the 92.3 ms session wall; no single host cost is claimed.

BASIS: FIX wall=154.780886 ms minus clean busy=122.375297 ms/pass gives outside-kernel time=32.405589 ms/pass. REFERENCE busy=85.100930 ms/pass gives outside-kernel time=16.677570 ms/pass against the frozen pin and 7.199070 ms/pass against the 92.3 ms session wall. This is host/between-kernel accounting, not a hardware claim.

DECOMPOSITION: busy gap=37.274367 ms/pass = attention +33.413139, matrix +6.778625, copies/staging +5.714318, offset by normalisation/rope/small -5.773204 and weight unpack/dequant -2.858511. The two winning classes are retained; no class is hidden.

COMPONENTS:
- identity/output-gate work: cost_status=UNPRICED; timed_region=Outside per-rep wall and outside the clean nine-pass trace windows. evidence=evidence/p13-1218/r87-attempt1/r70_probe.py output_gate block; R.identity_run(..., 8) and the extra model call occur after timed reps..
- token derivation: cost_status=UNPRICED; included in the residual, not separately timed.; timed_region=Inside the per-rep wall through R.identity_run/generate_step. evidence=harness/run.py identity_run; banked per-rep wall records contain no host-phase timer..
- first-decode enqueue and sync: cost_status=UNPRICED; host enqueue/sync has no separate printed duration.; timed_region=Inside the per-rep wall; decode kernel rows are after the clean prefill boundary and are excluded from R99 busy time. evidence=harness/run.py identity_run and the R87 trace boundary rule..
- allocator and cache bookkeeping: cost_status=UNPRICED; counters and byte fields are printed, durations are not.; timed_region=Inside the per-rep wall because snapshot() and counter reads precede end_ns. evidence=evidence/p13-1218/r87-attempt1/r70_probe.py snapshot and per-rep record fields..
- profiler cost: cost_status=OBSERVED_WALL_DIFFERENCE_NOT_PROFILER_ONLY; timed_region=Profiled legs only; unprofiled wall remains the gate basis. evidence=R87 raw unprofiled/profiled wall pairs; R94 results explicitly mark wall_pair=PROFILED_DIRECTIONAL_ONLY..

PROFILER PROXY: FIX paired wall-difference median=9.654209 ms, range=-63.551486 to 30.570136 ms; REFERENCE median=1.400211 ms. These are observed wall differences, not profiler-only costs, and do not enter the unprofiled host-tail residual.

ONE MEASUREMENT: budget at most 2 card minutes. Run one unprofiled one-rep phase-timer control on the unchanged wheel with the same prompt and no profiler. Time token derivation, first-decode enqueue/sync, allocator/cache snapshots, and output-gate work separately; print phase milliseconds and total wall. This prices the remaining residual without changing model, weights, answer key, or the clean kernel basis.

STATUS: zero card; no build, decode, answer-key, anchor, vLLM, PR merge, or hardware claim. R100 remains a separate ordered build and paired run.
