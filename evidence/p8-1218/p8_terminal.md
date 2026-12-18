# P8 TERMINAL (12-18, the reference's per-op shape, the decode-leg question)

The per-op split on the reference, phi4-mini (the same gguf 638ab78d, the same prompt sha d28eebde), two forms x two vehicles = 4 runs, back to back, one fresh process each. The instrument is the 70ac00b1 patched build (GGML_PERF=1: the per-op wall at the per-op dispatch + the end-of-graph sync tail); the unpatched vehicle is f10ff3b (ed1c14f3).

## The run

- Stamps: P8-START 13:56:43 -> P8-DONE 13:56:57 = 14 s. 4/4 result files, rc=0 on all four. The offload gate (the "offloaded 33/33 layers to GPU" line) present in all four runs (the CPU-build lesson held).
- Digests: gguf 638ab78d9a60d636c768b0f0dbf9dcf7; prompt d28eebdebd0506d6; unpatched ed1c14f381a2fc1a46ed058ded5f1854; patched 70ac00b1f7f6cfec572722ec1b41deb7.
- Idle: 1325 s (22.1 min) from the P7 finish (13:34:52) to this launch - the record corrections (the P7 ruling + the F8 bank) + the p8 pre-flight window (the accepted class).
- Identifier: tree 0 (the live ERE scan at the tip, the seven families), the p8 commits' diff 0. The a1 terminal scan was a DEAD GUARD (grep's default BRE reads the bare pipe as a literal - the p7 class, on the record); the corrected ERE scan is the record.

## The wall pairs (shown before any per-op number - the level pair, the instrument cost inside every number)

- form-a (prefill only): unpatched 111.84 ms vs patched 106.03 ms = instrument cost -5.81 ms (-5.19%) - the drift class (the patched ran second, the warmer state; the S2 pre-validation was -2.5%, the same sign).
- form-b (prefill + 256 decode): unpatched 2403.89 ms vs patched 2408.47 ms = +4.58 ms (+0.19%) - the within-noise class.

## The per-op table, form-a (prefill only; coverage 120.6% = SHAPE-ONLY per the P8 ruling, the remainder -21.86 ms always printed)

n_op_lines 1405; op-sum 84.30 ms; sync tail 43.59 ms. The sum + tail exceeds the instrumented wall (127.89 > 106.03): the dispatch walls overlap the GPU completion (the async class) - the sync tail double-counts the enqueued work. P8 RULING (cloudy, the guard defect his): the one-sided floor (>= 85%) waved the 120.6% through; the band is now TWO-SIDED (85-100% = a partition; > 100% = overlap, shape only; 100% exactly = the sync did not serialize, patch defect, VOID; < 85% = unaccounted GPU work remains, VOID). This table is banked as SHAPE-ONLY (the class ordering and the rough shares) - never as a partition, never as ms that sum to the wall.

| op class | ms | % of op-sum | % of wall | n |
|---|---|---|---|---|
| MUL_MAT | 26.51 | 31.45 | 25.00 | 509 |
| FLASH_ATTN_EXT | 17.65 | 20.94 | 16.65 | 128 |
| ADD | 16.86 | 20.00 | 15.90 | 251 |
| GLU | 7.99 | 9.47 | 7.53 | 127 |
| ROPE | 6.18 | 7.33 | 5.83 | 128 |
| GET_ROWS | 6.04 | 7.17 | 5.70 | 6 |
| SET_ROWS | 2.74 | 3.26 | 2.59 | 128 |
| SCALE | 0.33 | 0.39 | 0.31 | 128 |

The reference's prefill is GEMM + attention + the elementwise classes: MUL_MAT (the QMM/GEMM class) 31.5% of the op-sum, FLASH_ATTN_EXT 20.9%, the elementwise (ADD/GLU/ROPE/SCALE) ~38% combined. GET_ROWS/SET_ROWS (n=6/128) are the KV-cache row traffic.

## The per-op table, form-b (prefill + 256 decode; coverage 3.0% = VOID as a partition per the two-sided band, the remainder 2335.53 ms always printed)

n_op_lines 2317; op-sum 64.17 ms; sync tail 8.77 ms. The decode kernels execute ASYNC (the dispatch returns before the GPU completes), so the dispatch-wall instrument cannot partition the decode GPU time - the 2335.53 ms remainder is the async class, printed, not explained. P8 RULING (the two-sided band): coverage < 85% = unaccounted GPU work remains, VOID. THE KERNEL-TRACER ROUTE IS DEAD FOR TOOLING GROUNDING, INDEPENDENTLY OF FORM-B (the P5c tooling evidence, stated as a tooling gap, never as a hardware excuse): rocprof v1 unsupported on this device, v2 aborts (the navi4x hardware class), v3 absent from the ROCm 7.2.0 install - a blocked-instrument item for the operator. The live route = the per-op-sync instrument (the P9 order). The prefill portion of form-b carries the same shape as form-a (MUL_MAT n 769 = 509 prefill + 260 decode, one per token + 4).

| op class | ms | % of op-sum | % of wall | n |
|---|---|---|---|---|
| MUL_MAT | 21.07 | 32.83 | 0.87 | 769 |
| ADD | 12.28 | 19.13 | 0.51 | 255 |
| FLASH_ATTN_EXT | 11.54 | 17.98 | 0.48 | 256 |
| GLU | 6.67 | 10.40 | 0.28 | 255 |
| ROPE | 5.23 | 8.15 | 0.22 | 256 |
| GET_ROWS | 4.75 | 7.40 | 0.20 | 14 |
| SET_ROWS | 2.21 | 3.44 | 0.09 | 256 |
| SCALE | 0.43 | 0.67 | 0.02 | 256 |

## The rates (from the same runs; the a1 print's unit bug corrected in this post-read: the a1 lines printed tokens/ms labelled tok/s)

- form-a: unpatched 8744.6 tok/s (111.84 ms / 978); patched 9223.9 tok/s (106.03 ms / 978).
- form-b: unpatched prefill 9605.1 tok/s (101.82 ms / 978) + decode 111.20 tok/s (2302.07 ms / 256); patched prefill 9418.1 tok/s (103.84 ms / 978) + decode 111.08 tok/s (2304.63 ms / 256).
- The form-b unpatched prefill 9605.1 sits at 0.04% of the banked 12-09 anchor (9609.1) in-session (the anchor untouched, context only). The decode 111.20 is the P4 111.34 class, the banked anchor's 111.7 class - the decode leg is stable.

## The read (stated, not oversold)

1. The prefill per-op shape is banked (form-a SHAPE-ONLY, the P8 ruling): the reference's prefill cost ordering is MUL_MAT 31.5% + FLASH_ATTN_EXT 20.9% + the elementwise classes ~38% of the op-sum (the class ordering and the rough shares - never as a partition, never as ms that sum to the wall).
2. The decode per-op shape is NOT capturable by this instrument (form-b VOID at 3.0% per the two-sided band): the decode kernels are async - the dispatch wall is the launch cost, not the GPU time. The honest negative, printed with the remainder. SEPARATE FACT (the causal phrasing corrected per the P9 pre-flight): the kernel-tracer route (the rocprof class) is dead for tooling grounding, independently of form-b's coverage - v1 unsupported on this device, v2 aborts (the navi4x class), v3 absent (the P5c tooling evidence) - a blocked-instrument item for the operator, stated as a tooling gap, never as a hardware excuse. The live route = the per-op-sync instrument (the P9 order).
3. The instrument cost is stated next to every figure (the level pair): -5.19% (form-a, the drift class) / +0.19% (form-b, the within-noise class).

## Bank

- Raw primary: reports/p8-1218 (5 files, the find-based md5 manifest).
- Tracked: evidence/p8-1218 (the scrubbed copy, 570 hits to zero across all seven families, the leak scan 0).
- Commits: 3f31d53 (the launcher, pre-run) -> dfc330b (the run + the bank + the F8 scrub miss) -> b84aa57 (the F8 scrub, the 35 hits to zero).
