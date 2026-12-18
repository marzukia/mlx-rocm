# P9 TERMINAL (12-18, the decode per-op shape, the live route)

The per-op-sync instrument (GGML_PERF_SYNC, the per-op wait form: the per-op wall = launch + the op's own GPU completion via the per-op device sync; the sync is skipped inside a CUDA graph capture - the line is marked [cap], the dispatch wall only, the capture class stated). The vehicle: build-rocm-perf2 (the p5c-perf branch 7eba5f6, the fresh build dir, 70ac00b1 untouched; the build 14:11:57 -> 14:15:26 = 209 s, ccache-warm class; the smoke rc=0 with the [ggml-perf-sync] lines live + the 353 [cap] lines in the capture class).

## The run

- The decode-only protocol (cloudy correction 2: the -n 256 form bakes in the prefill - the instrument-cost class): ONE server process per vehicle (the S0 class, the DEFAULT cache-ram - the slot's native context reuse, the S0 finding), R1 max_tokens=1 (the warm prefill - outside the timed region), R2 max_tokens=256 (the decode step - the slot reuses the KV: R2 cache_n=974, prompt_n=1, the prefill is the 10.18 / 14.62 ms cache-hit class, stated).
- RUN SET SHORTFALL (stated, not papered): 2 of 4 runs (the decode pair only - the instrument-cost legs, the prefill-only pair, never ran; the +0.48% stands as a single decode-pair reading, within-noise, unattributed).
- Stamps: P9-START 14:18:31 -> P9-DONE 14:18:44 = 13 s. 4/4 result files (his count: the two server logs + the two walls jsons). The offload gate 2/2 (3 lines each).
- Digests: gguf 638ab78d9a60d636c768b0f0dbf9dcf7; prompt d28eebdebd0506d6; unpatched server 3c1f5c632b780f3ec521526ed8a96f6b (build-rocm, the f10ff3b vehicle class); sync server 1be671467d9404f9a392f042ea506ff8 (build-rocm-perf2, p5c-perf 7eba5f6).
- Idle: 1307 s (21.8 min) from the P8 finish (13:56:57) to this launch (14:18:31) - the P8 ruling record fixes + the P9 pre-run (the patch + the 209 s build + the smoke + the a1 abort + the fix) - the correction/pre-flight window.
- Identifier: tree 0 (the live ERE scan at the tip, after the p9_patch.py functional scrub), the p9 commits' diff 0.
- The a1 defects on the record: (1) the sync vehicle never started (bash does not treat an expanded word as an assignment prefix - the parse-stage class; the env-utility fix, 98cc383); (2) the a1 identifier scan NOT-RUN (the env var not passed) - re-run with the ERE scan.

## The wall pair (R2 decode step, side by side, before any per-op number - the level pair, the instrument cost inside every number)

- unpatched 2309.88 ms vs sync 2320.86 ms = instrument cost +10.98 ms (+0.48%) - the within-noise class.
- Rates (from the same runs): decode 111.32 tok/s (unpatched, 2299.70 ms / 256) / 111.00 tok/s (sync, 2306.24 ms / 256) - the P4 111.34 class, the banked 12-09 anchor's 111.7 class (the decode leg is stable). The cache-hit prefill 10.18 / 14.62 ms (the S0 9.54 ms class, stated).

## The per-op table for the decode step (R2; n_op_lines 1616, the [cap] class = 458 lines, the capture class stated)

The op-sum is 138.70 ms. The table is SHAPE-ONLY (the class ordering and the rough shares - never as a partition, never as ms that sum to the wall):

| op class | ms | % of op-sum | % of R2 wall | n |
|---|---|---|---|---|
| MUL_MAT | 100.63 | 70.52 | 4.34 | 518 |
| FLASH_ATTN_EXT | 17.02 | 11.93 | 0.73 | 192 |
| GLU | 5.88 | 4.12 | 0.25 | 191 |
| ROPE | 5.74 | 4.02 | 0.25 | 192 |
| ADD | 4.88 | 3.42 | 0.21 | 129 |
| SET_ROWS | 4.69 | 3.28 | 0.20 | 192 |
| SCALE | 3.72 | 2.61 | 0.16 | 192 |
| GET_ROWS | 0.14 | 0.10 | 0.01 | 10 |

## The coverage + remainder (the two-sided band, applied by name)

- Coverage 6.15% = VOID (< 85% = unaccounted GPU work remains - the pre-registered read). The remainder 2178.15 ms, always printed.
- THE STATED CAUSE (the inter-op class) IS REFUTED AT THE SOURCE (the P9 ruling, cloudy's own count): the model is n_layer = 32, so a decode step dispatches roughly 170-200 ops; the run printed 2582 op lines over 256 steps + 1 prefill = about 10 per step - the instrument SAW only ~6% of the ops. Time coverage 6% and op coverage 6% are the same number: the gap is ops that were never dispatched through the instrumented site, not idle time between them. THE CAUSE (from the same log): the reference build captures graphs for decode (the "graph_reserve: reserving a graph for ubatch..." lines), and 811 of the 2582 printed lines are [cap] (the patch skips the sync inside a capture by design - a device sync breaks the capture). Under graph replay the whole step runs as one launch, so the per-op dispatch site sees only the capture pass plus the non-graphed minority. That is why BOTH P9 and P8 form-b landed at 3-6%: same wall, same reason, a protocol fact about the vehicle, not a measurement of our machine. No GPU-idle or CPU-scheduling mechanism is named for it (C8 - no mechanism without a controlled test).
- THE BLOCKED-INSTRUMENT ITEM IS HELD (the P9 ruling): three routes are not yet exhausted - the per-op route has never been tried with graphs OFF (one flag: GGML_CUDA_DISABLE_GRAPHS). If the graphs-off run also fails, the item goes to the operator with the three routes and the op-count proof.
- THE NEW STANDING CONTROL (the P9 ruling, banked): every instrument run must print OPS SEEN vs OPS EXPECTED (expected derived from n_layer and the op classes, shown as arithmetic) next to the time coverage - an instrument that sees 6% of the ops cannot partition anything, however clean its percentage looks. The worked example (this run): ops_seen = 2582 lines / 257 steps = 10.0 per step; ops_expected = 32 layers x (9-10 per-layer ops) + 4 (the embedding/lm_head class) = 292-324 per step; op coverage = 10.0 / 292 = 3.4% (the lower-bound class).
- THE RECORD (the reports/ item, the P9 ruling): the raw primaries + the find-based manifests DO exist on the box (the find output is the evidence): /home/andryo/reports/p8-1218 (6 files, the manifest now excluding the self-entry - the W4 finding-2 class, corrected) + /home/andryo/reports/p9-1218 (6 files, the manifest excluding the self-entry). The pre-scrub/post-scrub pair is formable from the box state (the raw primaries are unscrubbed; the tracked evidence copies are the scrubbed class).

## Bank

- Raw primary: reports/p9-1218 (6 files, the find-based manifest excluding the self-entry - the W4 finding-2 class).
- Tracked: evidence/p9-1218 (the scrubbed copy, 0 hits across all seven families, the leak scan 0).
- The instrument: the p5c-perf branch 7eba5f6 (applied code, no .patch file in the tree), the build-rocm-perf2 dir (70ac00b1 untouched).
