# R214 build provenance

PRODUCT_COMMIT=a1259bf15a6c3a21376b8e718cbc3a6ac56b009d; PRODUCT_DELTA=R214_COUNTERS=1 adds aggregate atomic phase counters and sampled host wall timing without dtype or algorithm changes; CODE_INSERTIONS=141; CODE_DELETIONS=1; LOOP_ALGORITHM=UNCHANGED; INSTRUMENT_FORK=NONE.
PROBE_FIX=8f1785fa9262f336fef1b883c75f6c234a477082 corrected HIP enum and namespace errors; product delta and original insertion count are unchanged.
FIRST_PROBE=start_iso=2026-12-23T00:38:52Z; done_iso=2026-12-23T00:38:55Z; elapsed_s=3; rc=1; errors=hipDeviceToHost undeclared and R214CounterState/r214_counter_state namespace errors; the first log was overwritten by the retry and is not claimed as preserved raw evidence.
SECOND_PROBE=start_iso=2026-12-23T00:39:17Z; done_iso=2026-12-23T00:40:10Z; elapsed_s=53; rc=0; raw=provenance/r214-probe.log and provenance/r214-probe-session.env.
FULL_BUILD=start_iso=2026-12-23T00:40:18Z; done_iso=2026-12-23T00:43:18Z; elapsed_s=180; rc=0; raw=provenance/r214-full-build.log and provenance/r214-full-build-session.env.
WHEEL_MD5=523880d385c5f860c8efda097ed478b4; DURABLE_COPY_MD5=523880d385c5f860c8efda097ed478b4; DURABLE_COPY=<HOME>/mlx-rocm/evidence/r214-1218/libmlx.so; both MD5 values match.
ARMS=start_iso=2026-12-23T00:43:50Z; done_iso=2026-12-23T00:44:03Z; elapsed_s=13; rc=0; control and candidate each rc=0; raw=raw/ and provenance/r214-arms-driver.log.
SCOPE=one full build and two unprofiled arms on the same wheel; no external profiler; no other build or card; decode=FROZEN; PR=#14_HEAD_ff7bb258_UNCHANGED; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
