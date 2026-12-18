# P9 TERMINAL (12-18, the decode per-op shape, the live route)

The per-op-sync instrument (GGML_PERF_SYNC, the per-op wait form: the per-op wall = launch + the op's own GPU completion via the per-op device sync; the sync is skipped inside a CUDA graph capture - the line is marked [cap], the dispatch wall only, the capture class stated). The vehicle: build-rocm-perf2 (the p5c-perf branch 7eba5f6, the fresh build dir, 70ac00b1 untouched; the build 14:11:57 -> 14:15:26 = 209 s, ccache-warm class; the smoke rc=0 with the [ggml-perf-sync] lines live + the 353 [cap] lines in the capture class).

## The run

- The decode-only protocol (cloudy correction 2: the -n 256 form bakes in the prefill - the instrument-cost class): ONE server process per vehicle (the S0 class, the DEFAULT cache-ram - the slot's native context reuse, the S0 finding), R1 max_tokens=1 (the warm prefill - outside the timed region), R2 max_tokens=256 (the decode step - the slot reuses the KV: R2 cache_n=974, prompt_n=1, the prefill is the 10.18 / 14.62 ms cache-hit class, stated).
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
- The per-op-sync instrument does NOT partition the decode GPU time either: the per-op walls (138.70 ms, the per-op device sync included) cover 6.15% of the R2 wall. The remainder is the inter-op class (the CPU scheduling between the per-op calls and/or the GPU idle gaps - not named, stated).
- The blocked-instrument item (for the operator, stated as a tooling gap, never as a hardware excuse): on this box, BOTH per-op instrument forms failed to partition the decode GPU time (the P8 dispatch wall: form-b 3.0%; the P9 per-op-sync: 6.15%), and the kernel-tracer route is dead on tooling grounds independently (the rocprof class: v1 unsupported on this device, v2 aborts the navi4x class, v3 absent from the ROCm 7.2.0 install).

## Bank

- Raw primary: reports/p9-1218 (6 files, the find-based manifest excluding the self-entry - the W4 finding-2 class).
- Tracked: evidence/p9-1218 (the scrubbed copy, 0 hits across all seven families, the leak scan 0).
- The instrument: the p5c-perf branch 7eba5f6 (applied code, no .patch file in the tree), the build-rocm-perf2 dir (70ac00b1 untouched).
