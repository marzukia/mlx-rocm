# P10 TERMINAL (12-18, the per-op shape with graphs OFF - the route never tried)

The per-op-sync instrument with GGML_CUDA_DISABLE_GRAPHS=1 (graph.cuh:66, the one flag). The sync vehicle: build-rocm-perf2 (1be67146, p5c-perf 7eba5f6). The unpatched vehicle: build-rocm (3c1f5c63, the f10ff3b class). The decode-only protocol (the P9 class): R1 the warm prefill outside the timed region, R2 the decode step (the slot's native context reuse, the S0 finding: R2 cache_n=974, prompt_n=1).

## The run

- Stamps: P10-START 14:29:43 -> P10-DONE 14:29:57 = 14 s. 4/4 result files (his count: the two server logs + the two walls jsons). The offload gate 2/2 (3 lines each).
- Digests: gguf 638ab78d9a60d636c768b0f0dbf9dcf7; prompt d28eebdebd0506d6; unpatched 3c1f5c632b780f3ec521526ed8a96f6b; sync 1be671467d9404f9a392f042ea506ff8.
- The graphs-off verification (the a1 GATE2 defect on the record: the launcher's graphs-off check grepped graph_reserve - the CPU-side llama-context allocation, present in EVERY run, not a discriminator: P9 24 / P10 24; the actual signals): the [cap] lines = 0 in both P10 logs (P9: 811) + the per-op line count (the full per-op path: 59324 lines = 231.7 per step, vs P9's ~10 per step, the graph-replay class) - the graphs WERE off, the runs count.
- Idle: 673 s (11.2 min) from the P9 finish (14:18:44) to this launch - the P9 ruling record fixes + the P10 pre-run (the launcher + the GATE2 fix) - the correction/pre-flight window.
- Identifier: tree 0 (the live ERE scan at the tip), the p10 commits' diff 0.

## The walls (side by side, before any per-op number)

- The wall pair (R2, graphs off): unpatched 2358.24 ms vs sync 3449.34 ms = instrument cost +1091.10 ms (+46.27%) - the per-op sync serializes 59324 ops (the sync-overhead class, stated next to every figure).
- The graph cost (b graphs-off vs the banked graphs-on wall, the third point not re-run): graphs_off 2358.24 ms vs graphson_banked 2309.88 ms = +48.36 ms (+2.09%).
- Rates (from the same runs): unpatched decode 109.03 tok/s (2348.05 ms / 256) vs the banked graphs-on 111.32 tok/s (the 2.1% class); sync decode 74.53 tok/s (3434.74 ms / 256, the serialized class). The cache-hit prefill 10.19 / 14.60 ms (the S0 9.54 ms class, stated).

## The per-op table for the decode step (R2, graphs off; n_op_lines 59324, the [cap] class = 0 lines, the capture class stated)

The op-sum is 3410.68 ms. The table is the reference's NON-GRAPH decode shape (context, never a board figure, never a percentage of the anchor):

| op class | ms | % of op-sum | % of R2 wall | n | per step |
|---|---|---|---|---|---|
| MUL_MAT | 2345.25 | 68.96 | 67.99 | 17150 | 67.0 (2.1/layer) |
| FLASH_ATTN_EXT | 314.40 | 9.25 | 9.11 | 8256 | 32.3 (1/layer) |
| SET_ROWS | 189.31 | 5.57 | 5.49 | 8256 | 32.3 (1/layer) |
| ROPE | 183.18 | 5.39 | 5.31 | 8256 | 32.3 (1/layer) |
| GLU | 175.34 | 5.16 | 5.08 | 8255 | 32.2 (1/layer) |
| SCALE | 172.33 | 5.07 | 5.00 | 8256 | 32.3 (1/layer) |
| GET_ROWS | 10.68 | 0.31 | 0.31 | 514 | 2.0 |
| ADD | 10.19 | 0.30 | 0.30 | 381 | 1.5 |

The class-share comparison against our own W3 split (GEMM 39.7 / attention 8.5 / rest 51.6%, context only): the reference's non-graph decode is GEMM-class 68.96% vs our 39.7%; attention 9.25% vs our 8.5%; the rest 21.8% vs our 51.6%. The reference's decode is GEMM-dominated; our W3 split carries a larger rest class.

## The coverage + remainder (the two-sided band, applied by name)

- Coverage 98.59% = PARTITION (85-100% = the per-op sum accounts for the wall). The remainder 48.65 ms, always printed.
- THE OPS ARITHMETIC (the new standing control): n_layer = 32; the per-layer op class from this run's op names = MUL_MAT 2.1 + FLASH_ATTN_EXT 1 + SET_ROWS 1 + ROPE 1 + GLU 1 + SCALE 1 = 7.1 per layer; ops_expected = 32 x 7.1 + 3.5 (the ADD 1.5 + GET_ROWS 2 class) = 232 per step; ops_seen = 59324 / 256 = 231.7 per step; op coverage = 231.7 / 232 = 99.9%. (The pre-registered expected arithmetic (9-10 per layer = 292-324) over-estimated the per-layer class - the data-derived class is 7.1; the instrument saw essentially all the ops, stated.)

## The pre-registered reads, applied by name

- (i) does NOT fire as written: the time coverage lands 85-100% (98.59%), but the ops-seen/ops-expected against the pre-registered expected (292 lower bound) is 79.4% - below the 90% gate. The data-derived expected (232) gives 99.9% (the arithmetic above, stated). The table stands as the reference's NON-GRAPH decode shape (context only) on the time-coverage ground, with the op-count caveat stated.
- (ii) does not fire: the coverage is 98.59%, not < 85% - the per-op route is NOT closed; it works with graphs off.
- (iii) does not fire: the graphs-off wall (2358.24) is +2.09% vs the banked graphs-on wall (2309.88) - below the 5% threshold. Graph capture is NOT a named lever on this evidence (the 2.09% is the drift class, stated).

## The free code read (no GPU - does OUR path capture or reuse compiled graphs at all in decode)

The answer: NO, in the current tree - the mechanism is implemented but dormant (no callers):
1. `use_hip_graphs()` (the automatic HIP-graph batching, the MLX_USE_HIP_GRAPHS gate): default OFF, "this path is permanently off" (device.cpp:41-49: the rebuild-every-eval graph-build path is a net loss vs eager; the prefill variant segfaults on RDNA3.5).
2. `graph_decode_mode()` (the single-graph decode mode: "the whole single-token forward becomes one graph, committed once at finalize, refreshed via ExecUpdate" - device.cpp:798-801; "Decode-mode keeps the whole forward in one graph" - eval.cpp:49-51): default false, NEVER SET (the setter gpu_set_graph_decode_mode is defined, eval.cpp:131, but no caller in the tree).
3. `decode_capture_*` (the build-once capture/replay: "run the whole forward with graphs OFF (every kernel launches on stream_), wrap it in one stream capture, and relaunch that single exec each token. The deterministic decode arena makes every token's buffer addresses identical, so the captured exec's baked pointers stay valid; per-token input/position/GDN-state are injected into those fixed buffers before each relaunch" - device.cpp:807-810): implemented + exported (device.cpp:812-930, 1234-1248) but NO CALLERS in the tree.
4. The DecodeArena (the bump allocator for HIP-graph decode, allocator.h:99-154): present (the begin/freeze_floor/end APIs).
5. The generate path (the installed mlx_lm generate.py:578): the per-token `model(y[None], cache=cache)` call - the eager eval path, no graph references.

The conclusion: our decode leg runs the eager per-op dispatch path (the P9 class, the graphs-off reference shape above is the like-for-like comparison); the dormant decode_capture_* + DecodeArena mechanism is the ready candidate if the decode gap is ever the target (the 1.3-2x class, not a percent or two).

## Bank

- Raw primary: reports/p10-1218 (5 files, the find-based manifest excluding the self-entry - the W4 finding-2 class).
- Tracked: evidence/p10-1218 (the scrubbed copy, 0 hits across all seven families, the leak scan 0).
- The GATE2 defect: the launcher's graphs-off check grepped graph_reserve (the CPU-side allocation, not a discriminator - P9 24 / P10 24); the corrected gate (the [cap] count + the per-op line count) is committed; the a1 runs count on the actual signals (0 [cap] lines, the full per-op path).
