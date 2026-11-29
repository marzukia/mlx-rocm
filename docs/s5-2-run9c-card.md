# S5-2 RUN 9c card — the Q2_K file-vecdot residual-structure A/B (measure+fix)

Date: 2026-11-29 (box session, RX 9070 XT / gfx1201, ROCm 10.1 guest userland; the 9B vehicle referenced in lane docs = the 27B Q2_K weights) Baseline: the 9b trim build (d57d36c2, venv-s9b2) — the 84B staging trim that closed the 2x84B double-load at 1138-1142 ms/step. Fix arm: venv-s9c, lib md5 **f5e4582016c495ee1557bc9353d0005c** (re-stamped — see the preflight note). Build-cache gate PASS: f5e45820 distinct from all 6 banked libs cdb74a5794 / 461473a3 / bfbb8b01 / 6969f668 / 296cb376 / d57d36c2 (and from the 89fa2af9 record, which is unrecoverable — see below).

## Preflight note (the salvage leg, 11:4x-12:3xZ)

The 9c run was wall-killed at 10:45:58Z mid 'venv-s9c finishing', but the on-box record shows the detached A/B session had **already completed all 7 legs before the kill** (ab3.log, 10:12:38Z -> 10:47:38Z, all RC=0, box clean pre/inter/post). The 'venv-s9c finishing' at the kill = the CTL-DEDUP / CTL-STREAM ablation builds (10:39-10:43Z, out of scope here).

Lib re-stamp: the card of record said the fix lib was 89fa2af9. At salvage preflight the venv-s9c lib = f5e45820 (the 10:03:20Z rebuild of the same three-lever tree state, s52r9c-src; 89fa2af9 found in no surviving lib or wheel on the box). The 10:03Z build log re-stamps the fix lib f5e45820 and the banked 9b2 d57d36c2 and carries S9C IMPORT OK 0.32.3.dev20261129+b9cb137. The tree face: s52r9c-src carries all three levers (`ggml_cuda_mmq_vec_dot_q2_K_file_streamed` in mmq-vec-dot.cuh + mmq.cuh, the xq81 launch-dedup in qmm.hip + kquant_file_gemm.hip); the CTL ablation trees confirm the lever split (CTL-DEDUP = control mmq + lever-1 qmm; CTL-STREAM = lever-2/3 mmq + control qmm). Re-stamp recorded: **f5e45820** (build-cache gate PASS vs all 6 banked).

## The residual structure being attacked

The 9b per-kb0 structure: each 256-K step = TWO 128-K vecdot calls. Each call stages its 84B weight block with a 21 x 4B cooperative load + barrier, and each 128-K window needs its 640-word y-tile loaded global->LDS serially (528 words of 84B... 10 rounds of 128 threads) + a barrier, with one y tile load and one sblk load per 128-K half — so per 256-K: 2 serial y-tile loads, 4 barriers, and a serial 84B load at the 256-K boundary (the first block of the 2nd call is loaded after the last k of the 1st call, un-overlapped). On top of the kernel, the host side launched one x-quant kernel per GEMM even when the SAME x (norm output) was already quantized by the previous GEMM of the step (the in_proj_qkv/z pairs, the mlp gate/up pairs — ~195/408 GEMMs per step were re-quantizing identical data).

## The three levers (all in one build)

1. **xquant launch dedup** (kquant_file_gemm.hip + qmm.hip): a per-stream "last-quantized-x" cache (stream -> pinned shared_ptr<Data> + K + M + dtype). A mmq op skips its x-quant launch when the stream's last mmq already quantized the same x (same Data identity, K, M, dtype). Safety: the pinned shared_ptr<Data> owns the buffer (its Deleter frees the allocation only on last release, so a freed allocation cannot be reallocated and re-keyed while cached); the functional graph never writes into a live tensor, so the buffer contents are invariant; the xq81 buffer is keyed by (x_tiles_pad, stream), and the same (K, M) means the same x_tiles_pad, so the cached xq81 data is exactly this x's quantization. A mismatch (the next step's norm output) re-quantizes.

2. **y-side load reduction** (mmq-vec-dot.cuh + mmq.cuh): the x_file branch no longer does 2 x 128-K calls per 256-K. ONE new function `ggml_cuda_mmq_vec_dot_q2_K_file_streamed` runs one continuous (kb0_stop-kb0_start)*256 pipeline per CTA. The y-side 2 tile loads per 256-K are overlapped with the k work: the prologue loads BOTH 128-K half tiles in one 2-word cooperative pass (10 rounds x 128 threads, 2 words per round), and each subsequent half tile is prefetched during the previous window's compute (after the per-k barrier, before the next window reads it — one load per 256-K steady state, hidden by 128 iterations of FMA work). Shared memory: the y tile is a 2 x (16 x 40-word) double-buffered window (5120 B) + 64 B ids + 192 B static sblk.

3. **cross-kb0 double-buffering**: the 84B sblk weight prefetch now SPANS the 256-K boundary — the last k of one 128-K half prefetches the first block of the next half, so the next block's global load overlaps the current block's compute (no serial load+barrier stall at the boundary). One __syncthreads per k (versus the 4 per 256-K of the 2 x 128-k structure).

Bit-identity argument (levers 2 + 3): the global-K visit order is identical (kb0*256 + 0..255 sequential; the even 128-half uses the 0-127 tile words, the odd half the 128-255 tile words — the same y half at each K as the 2-call structure, the k00=0/128 split folded into the window index); the staged 84B block per K is the same byte-identical copy (the per-k dequant + FMA sequence is unchanged, moved verbatim); the sum[] accumulation operands and order are unchanged. Gated at 16/64/128 (3848086972 / 387b252b / 23558e8f) — **the gate FAILED, see the A/B ledger.**

## Protocol

- A/B: the c7leak-r7.py harness (greedy, seed 42, 4096-token prompt, CH=256 prefill, K-cache to_quantized q8 group 64), MLX_KQFILE_MMQ_M1=1, release path (env unset), 15 s rocm-smi sampler (sclk/mclk), one flock holder, box clean pre / inter-leg / post.
- Determinism re-fire (the salvage leg): the ab3 128 leg was bit-identical while 16/64 diverged — a pattern that cannot be per-depth-deterministic under a fixed prefill, so the fix arm was re-fired at all three depths plus one base-16 control (same harness/env) to classify per-run nondeterminism vs per-depth determinism.
- GEMM face: the 64-step trace basis (the run-3 SDK-injected rocprof recipe over s52trd.py; the 1.1.0 build (the box rcp/new724 tree) — the 1.3.2 tool of record is NO-TRACE on this box; the 11-27 KPROF-verified env: dual LD_PRELOAD + ROCP_TOOL_LIBRARIES + ROCPROF_OUTPUT_PATH/FILE_NAME), s52trd-attribute.py innermost-window rule (step > layer > call). The 2-call trace smoke (the S4(1) infra gotcha) PASSES on the salvaged recipe (rows=5, dur_positive=5).
- Kill face (pre-registered): if the levers do not move the effective-GB/s face beyond the session-variance class, report and stop.

## Gates

- Build-cache: fix lib f5e45820 != all 6 banked — **PASS** (re-stamped, the 89fa2af9 record unrecoverable; see the preflight note).
- Import: S9C IMPORT OK 0.32.3.dev20261129+b9cb137 — **PASS** (10:03:29Z build log; re-verified at the salvage preflight, device GPU 0).
- MD5 bit-identity (BIND, 3848086972 / 387b252b / 23558e8f) — **FAIL** (the fix arm is per-run nondeterministic at all depths; see the ledger).
- Matched clock (the 15 s sampler per leg) — **PASS**: sclk 3337-3384 Mhz class in every leg of both arms; mclk 1258/1124/875 with the 1258 max dominant in every leg (the oracle's in-run class).
- Leak line — **PASS**: the identical 'destroyed 16 tracked run-515 no-destroy streams' (0 no-destroy) on all 11 legs.
- Prefill path untouched (the 27712 B non-file face) — carried (the 9b PR review verified the file-path-only scope; the 9c levers touch the same 4 files: kquant_file_gemm.hip, qmm.hip, mmq-vec-dot.cuh, mmq.cuh).

## A/B ledger

Two sessions: **ab3** (10:12:38Z-10:47:38Z, the pre-kill completion) and the salvage **refire** (11:50-12:10Z). WIP-SMOKE/BASE-16 first ran in the 08:52 session (1134.16 / 1142.13; that session's FIX-16 RC=124 timeout, then the 10:03Z rebuild + the ab3 re-run). The leak line is identical on every leg (destroyed 16 tracked run-515 no-destroy streams, 0 no-destroy) — omitted below.

| session | leg | ms/step p50 | md5 first100/full | exit |
|---|---|---|---|---|
| 08:52 | WIP-SMOKE (base 16) | 1134.16 | 3848086972 | 0 |
| 08:52 | BASE-16 | 1142.13 | 3848086972 | 0 |
| ab3 | WIP-SMOKE (base 16) | 1131.457 | 3848086972 | 0 |
| ab3 | BASE-16 | 1140.566 | 3848086972 | 0 |
| ab3 | FIX-16 | 1220.420 | e3f8adf0 | 0 |
| ab3 | BASE-64 | 1141.855 | 387b252b | 0 |
| ab3 | FIX-64 | 1231.162 | 6cbf4660 | 0 |
| ab3 | BASE-128 | 1505.936 (min 1146.42) | 6b3a4162 / 23558e8f | 0 |
| ab3 | FIX-128 | 1227.963 | 6b3a4162 / 23558e8f | 0 |
| refire | BASE-16 (control) | 1142.977 | 3848086972 | 0 |
| refire | FIX-16 | 1228.106 | 6d614d73 | 0 |
| refire | FIX-64 | 1230.659 | 0feac53d | 0 |
| refire | FIX-128 | 1222.409 | dfd20a18 / d4a6f750 | 0 |

MD5 gate reading (the expected face 3848086972 / 387b252b / 23558e8f full):
- 16: base 3848086972 (reproduced 3x, deterministic) vs fix e3f8adf0 -> 6d614d73 — **FAIL, the fix output changes per run** (the FIRST20 face: base 'yaha/buildheat invites...' vs fix 'yaha niger...'; divergence at token 2).
- 64: base 387b252b (deterministic, its first 20 = the base-16 first 20) vs fix 6cbf4660 -> 0feac53d — **FAIL, per run**.
- 128: ab3 fix 23558e8f full + 6b3a4162 first100 = bit-identical to base; the refire fix 128 diverged (dfd20a18 / d4a6f750) — **the ab3 128 match was the per-run lottery, not determinism**.
- Classification: the fix arm is per-run nondeterministic at ALL depths (6 of 7 fix legs diverged from the base face; one 128 hit the base trajectory). The base arm is bit-deterministic (3/3 reproductions). Greedy + fixed seed, so a per-run token change is a per-run GEMM/quant numerics change — the levers broke the bit-identity argument (the pre-registered gate FAIL).

Step-wall face (secondary): fix ~+8% slower at 16/64 (1220/1228/1231 vs 1131/1140/1141); at 128 the ab3 base leg carried a heavy tail (p50 1505.94, min 1146.42, max 1608.59 — the 16GB HBM-pressure class) while the fix 128 legs were smooth (p50 1227.96 / 1222.41, p95 ~1224-1233).

## GEMM face (the 64-step trace legs)

Face: effective GB/s = 5.70 GB (GEMM_OTHER weight traffic / step, M64) / GEMM_OTHER ms/step. Floors: 25.00 ms (in-run, 228 GB/s) / 15.36 ms (boost, 371 GB/s). 9b proportional reference: GEMM_OTHER ~544.9 ms/step (10.46 GB/s effective).

| arm | GEMM_OTHER ms/step | effective GB/s | wall p50 ms/step | GPU share |
|---|---|---|---|---|
| 9c BASE (d57d36c2) | 647.167 | 8.81 | 1423.02 | 93.33 |
| 9c FIX (f5e45820) | 700.642 | 8.13 | 1500.71 | 93.83 |

Both arms bit-identical in this trace run (md5 eb4aa060 — the named trace-vehicle face, 64/64 steps, win_count 30400 each; the run-3 shadow recipe, not the release path). The face moves the WRONG way: the fix arm is +53.5 ms/step (+8.26%) slower on GEMM_OTHER, +77.7 ms (+5.45%) on wall. The GDN_GEMM / ATTN_GEMM / LMHEAD buckets track each other within 2-8% (551.7/566.8, 119.2/129.4, 15.3/16.1) — the lever's own face is the outlier, exactly where levers 2+3 land. The lever-1 xquant dedup savings (the ~195/408 skipped re-quant launches) are not visible as a bucket gain: the x-quant work sits inside the GEMM buckets (the kqfg kernels, 2653 ms/step of overlapped kernel time in the base mix), and the streamed-kernel regression swamps it. Session-variance reference: the same base lib measured 544.9 ms/step in the 9b session and 647.2 here (an 18.8% session/clock-class spread on the profiled face) — the +8.26% within-session base-vs-fix gap is smaller than that class, but it is consistent and same-direction across every independent measurement (the profiled 64 face +8.26%, the unprofiled 16/64 faces +6.9/+7.8/+7.4%, 128 inconclusive on the base HBM tail), which a pure session-variance reading would not be. Both arms land nowhere near the floors (25.00 ms / 15.36 ms).

## Verdict

**FAIL on both pre-registered gates; per the kill face, report and stop — do not chase.**

- Gate 1 (MD5 bit-identity, BIND 3848086972 / 387b252b / 23558e8f): **FAIL**. The three-lever build (f5e45820) is per-run nondeterministic at all depths under greedy + fixed seed (6 of 7 fix legs diverged from the base face; the ab3 128 match was the per-run lottery — the refire 128 diverged). The base arm is bit-deterministic (3/3). The pre-registered bit-identity argument (identical K-visit order, byte-identical staged blocks, unchanged accumulation) did not hold: the levers changed the numerics. (The one 128 hit plus this trace run's eb4aa060 base==fix match show the fix arm's per-run output is a lottery over trajectories, not a single new fixed trajectory.)
- GEMM face (the deliverable): the levers do not move the effective-GB/s face in the positive direction — GEMM_OTHER 647.167 -> 700.642 ms/step (8.81 -> 8.13 GB/s, +53.5 ms / +8.26%), wall 1423.02 -> 1500.71 (+5.45%), the unprofiled A/B +6.9-7.8% at 16/64. The streamed 256-K pipeline (levers 2+3) regressed its own face faster than the xquant launch-dedup (lever 1) saved anything. No floor approach (25.00 / 15.36 ms).
- Kill face reading: "if the residual-structure levers do not move the effective-GB/s face beyond the session-variance class, REPORT IT, do not chase it" — the face moved, but in the negative direction, consistently across every measurement. **Verdict: the 9c three-lever build does not pass the pre-registered gates. Per the kill face, this is a report, not a chase: the residual-structure attack on the Q2_K file vecdot is parked at this result.**
- Carry for the next leg (not chased this run): (a) the fix arm's per-run nondeterminism is itself the headline — a numerics change in the GEMM/quant path under greedy decode, worth a separate diagnosis if the structure is ever revisited; (b) the 2-call structure's cross-launch overlap (two 128-K kernel launches per 256-K) appears to be worth more than the in-kernel prefetch the levers added — the streamed kernel serialized work the 2-call layout had been running concurrently; (c) the 128 base-leg HBM tail (p50 1505.94, min 1146.42, the 16GB-pressure class) makes 128 A/B inconclusive and is a separate face.
