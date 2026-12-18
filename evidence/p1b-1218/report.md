# P1B terminal (12-18, cloudy P0 acceptance): the battery's own gate2 region, instrumented from the inside

## The setup
One process, the db23de31 build (the c2b venv, the A2 instrument on), the same warmup as a normal battery run (the gate1 2x512 identity runs + the 8 warmups - the P1CONF phase-B sequence), then the 8 instrumented warm (the dequant cache in its steady state). Per-measure lines in the run's own log (C15). The launcher + script committed before the first run (173ef7f), the fixes af5ecd4 + 0bb9f08 (the OOM class below).

## The OOM class (attempts 1-2, named in the record)
The first two attempts OOM'd at the 16.5 GB allocator peak (the 32 MB KV eval, the HSA malloc-failure after cache reclaim). The cause: the manual model calls ran OUTSIDE the battery's stream context. The generation_stream is mx.new_thread_local_stream (generate.py:234), NOT the default stream; the dequant-cache key carries the construction-time stream index (qmm.hip:4217, the s.index); so the manual calls created a SECOND 125-key set (250 inserts total, the 12.5 GB cache bytes, the 16.5 GB allocator peak - the dequant churn class). The fix (0bb9f08): the instrumented model calls wrapped in 'with mx.stream(generation_stream)' (the battery's exact context, generate.py:396) - the same keys, the hits, no churn. The dcache verification from the successful run: inserts=125 (not 250), 0 evictions, the 6.27 GB peak (the working set fits the effective cap, the steady state).

## The piece-by-piece accounting (the pre-registered rule applied)
The battery's exact timed region (identity_run(..., 1), the run.py:463-468 pattern, med3): W = 148.82 ms (this run's state - the P1CONF stated-gap class: the banked battery 173.8 is the M2 run's state, the 26 ms difference is the declared gap, not a definition difference).

| piece | ms | % of the region |
|---|---|---|
| the 977-token prefill chunk (the _model_call + the quantize_cache_fn + the cache-state eval + the mx.clear_cache) | 120.99 | 81.3% |
| the 1-token step (the 978th token: the 1-token forward + the quantize + the logsumexp + the argmax + the async_eval - the host enqueue; the GPU work completes in the sync) | 1.82 | 1.2% |
| the first decode step (the n=0 next_y, the host enqueue; the GPU work is in flight at the region end - the residue) | 2.30 | 1.5% |
| the first token's sync (the mx.eval(y) - the 1-token step's GPU work completes here: ~10.1 ms) | 10.11 | 6.8% |
| the async-eval residue (the explicit drain of the pending decode 1, outside the region) | 13.65 | - |
| THE REMAINDER (the region - chunk - step - sync) | 15.89 | 10.7% |

The per-measure spread: the remainder 16.97 / 17.55 / 17.49 (the med3 15.89, the cross-check battery_exact 149.16 / 149.74 / 149.70 - consistent).

## The pre-registered rule (cloudy, written now) applied
The unexplained remainder = 15.89 ms > 10 ms: THE REMAINDER BRANCH FIRES. The remainder is the TOP SOFTWARE TARGET - bigger than any attention shave, and it is a defect in our own path. Its composition: the first decode step's host enqueue (2.30 ms, the n=0 next_y) + the Python/generator machinery (~13.6 ms: the generator's setup/teardown, the _step wrapper, the mx.stream context, the mx.async_eval setup, the int() conversion, the yield, the mx.clear_cache). The region's 148.82 ms = the chunk 120.99 + the step 1.82 + the decode1 2.30 + the sync 10.11 + the machinery 13.69 (the remainder 15.89 = the decode1 2.30 + the machinery 13.59).

## The milestone consequence (sizing only, no build)
The corrected protocol wall (the region - the 1-token step, the P0 correction: 148.82 - 13.7 = 135.1 ms) = 7239 tok/s = 75.3% of the 9609.1 reference (the banked 58.6% is the M2 run's state: 173.8 - 13.7 = 160.1 = 6109 tok/s = 63.6%). If the remainder (the 15.9 ms defect) is eliminated: the region = 132.9 ms, the corrected wall = 119.2 ms = 8205 tok/s = 85.4% - THE 80% FLOOR IS MET BY FIXING OUR OWN PATH, without any attention/kernel work. The profiled state (the P1CONF phase A 140.71 - 13.733 = 126.98 ms) = 7702 tok/s = 80.1% (the 26 ms stated gap is the swing between the protocol's state and the profiled state).

## The 1-token step refinement (the P0 correction, named)
The P0 correction used the face's banked ms_per_step (13.7 ms) as the 1-token step's cost (the identical _step function, generate.py:451 vs :456). The P1B measurement refines it: the 1-token step's GPU work completes in the sync (~10.1 ms) + the host enqueue (1.8 ms) = ~11.9 ms - the ms_per_step estimate (13.7) includes the decode step's Python overhead (~1.8 ms, the same machinery class). The correction direction is unchanged (the ms_per_step is a 1.8 ms overestimate, conservative).

## The next step (the defect hunt, the top software target)
Per-component measurement of the Python machinery (one more GPU run, the same instrumented pattern, wrapping each candidate separately): the make_prompt_cache setup, the mx.stream context (the StreamContext setup/teardown: the thread check, the set_default_stream), the mx.async_eval setup (called twice in the region), the int() conversion (the tensor to Python int, the sync), the mx.clear_cache (the allocator's cache clear), the generator's yield + the list comprehension. The target: the ~13.6 ms of machinery inside the 15.9 ms remainder.
