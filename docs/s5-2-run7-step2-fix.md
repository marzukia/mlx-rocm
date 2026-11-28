# S5-2 run 7, step 2 — the fix (minimal, lifetime/teardown only) + the AST check

Task 2 of RUN 7: implement the interpreter-exit release of the run-515 no-destroy streams (the mechanism from step 1). `allocator.cpp` only, 3 hunks (a 41-line registry block + one call site per leak site), banked at scripts/s52r7-leakfix.patch (the canonical diff of the pre-fix tree state vs the post-fix state; it round-trips clean — `patch -p0` onto the as-run tree reproduces the post-fix file byte-identical, md5 `1e3f5b0c`).

## The fix

A process-lifetime stream registry + one `std::atexit` handler (file scope in `namespace rocm`, allocator.cpp:1411–1443 of the post-fix tree):

- **In-run, byte-identical behavior**: the run-515 no-destroy policy is untouched — each per-chunk staging stream (the `shadow_chunked_copy` loop, call site at post-fix line 1538) and each in-capture private `raw_ptr` stream (call site at post-fix line 1767, qualified `rocm::track_stream_for_exit` — the `raw_ptr` path lives in the `allocator` namespace scope) is only *recorded* once its `hipStreamSynchronize` has completed. The run-506 KFD completion-event bookkeeping race is avoided exactly as before: the streams live to the end of the run.
- **At interpreter exit**: the single handler swaps out the registry and batch-destroys the tracked streams — `hipStreamSynchronize` (already complete; confirms nothing is queued) then `hipStreamDestroy`, with errors swallowed (`hipGetLastError`) and a one-line `[leakfix] exit: destroyed N tracked run-515 no-destroy streams` stderr marker. This retires the ROCr-runtime SharedSignals (the pool is owned by `libhsa-runtime64`, step 1) before the runtime's exit check. The handler is registered lazily on the first tracked stream, so it runs (atexit LIFO) before the runtime's pool check, which is registered at first pool use (device init, before any staging copy). If the ordering assumption is wrong the warning still prints and the gate fails loud — the A/B decides.
- **Bounded memory**: the registry holds exactly the stream handles the leak already held (a `hipStream_t` pointer each); no new allocation class.

## The AST check (before the GPU round)

`hipcc -fsyntax-only -I. -I/opt/rocm/include mlx/backend/rocm/allocator.cpp` (the lane toolchain, the same compiler the wheel build uses): **0 errors** on the post-fix file (the only diagnostics are the pre-existing C++20-defaulted-comparison warnings in `mlx/device.h` / `mlx/stream.h`, present in the as-run tree). One first-pass compile error (the unqualified `track_stream_for_exit` at the `raw_ptr` site — wrong namespace scope) was caught and fixed (qualified `rocm::`), then re-checked clean; the canonical patch is the post-fix state, so the banked patch carries the fix.

Commit early: this step committed before the gate-2 build (the t3629 zero-commit finding stays corrected).
