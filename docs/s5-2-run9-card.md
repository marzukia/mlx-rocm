# S5-2 run 9 — card: the quantized-gather kernel-limit discriminator (verdict: fixable cause, not a format limit)

**Verdict: the 61.7x GEMM_OTHER gap (5.70 GB, 980.7 ms/step, effective 5.82 GB/s vs the 359 GB/s READ floor at the in-run mclk 772 state) is a fixable kernel structure, not a Q2_K format/structure-class limit. The dequant-ALU probe (the S52R9-DEQKILL build, the Q2_K file-vecdot dequant chain removed, the weight loads + the FMA core kept) removed 22.1% of the step wall (1580.77 -> 1230.82 ms p50, +30.9% tok/s) at a ~60% dequant-op removal — the dequant ALU is a quarter to a third of the wall (measured lower bound 22.1%; ~34-37% full-removal extrapolation, labeled), and the dequant-ALU-free kernel is still dominated by the GEMM buckets — the serial, non-prefetched 4B/1B load structure at 2 waves/CU (no 16B vectorization, no cross-iteration prefetch, 4 CTA barriers + 2 global->LDS loads per 256-K, per-call xquant kernel + per-call malloc) is the dominant residual. Both named causes are in-family (guardrail 1): the format streams contiguously (84B blocks, K-major, read exactly once per CTA-k), the 2-bit extraction is ALU, and the banked T3388 dp4a port (1.42 GB/s, 6 waves/CU) is the same wall shape — the 359 GB/s floor is reachable for this format with a restructured kernel (the in-tree kqfg_mr 16B-vectorized LDS-staged pattern is the fix shape). All three gates PASS.**

## The gates, on the measured data (session 2026-11-29 00:51Z – 01:05Z, one flock-held holder, box clean pre/inter/post; the 15 s sampler: dcefclk 219 MHz level-1, busy 100% on both A/B arms)

| leg | venv / lib | maxtok | ms/step p50 | md5 first100 | rc |
|---|---|---|---|---|---|
| SMOKE-R9 (WIP-SMOKE) | venv-r7 `bfbb8b01…` (clean-exit variant) | 16 | 1576.4 | `3848086972…` (record, exact) | 0 |
| A-VEH-R9 (vehicle) | venv-r7 `bfbb8b01…` | 16 | 1580.8 | `3848086972…` (record, exact) | 0 |
| B-PROBE-R9 (probe) | venv-r9probe `6969f668…` (+ S52R9-DEQKILL) | 16 | 1230.8 | `0f8d32c6…` (diverged by design — timing arm, tokens not gated) | 0 |

1. **WIP-SMOKE (before GPU investment): PASS** — decode start clean, 16 tokens, p50 1576.4 ms (the ~1579 vehicle class), md5 exact to the banked 16-token record, `[cfgq2k] J_best=16 cfg.I=64 nthreads=128` (the file-vecdot path active), clean exit (`[leakfix] destroyed 16 tracked…` — the 1384/2520 leak class stays closed), box clean pre/post.
2. **Probe build gate: PASS** — probe lib md5 `6969f668…` != vehicle `bfbb8b01…`, import OK, BUILD-RC=0, patch applied clean (2 markers; the patched `mmq-vec-dot.cuh` md5 `d79614b8…` vs as-run `2009af93…`).
3. **The A/B (matched clock, same harness/env): PASS** — delta 349.95 ms/step = 22.1% of the step; both arms on the file path (the same `[cfgq2k]` line), the same in-run clock state (dcef 219, busy 100), box clean pre/inter/post.

## The scope items, landed

- **(ii) + (iii)** — step 1 (`docs/s5-2-run9-step1-qgather-analysis.md`): the source-banked access pattern (contiguity: full 84B stream, read once per CTA-k; granularity: 4B/1B scalar by explicit gfx1201 choice; no cross-iteration prefetch; the xquant butterfly = per-call `mmq_quant_in_q8_1_mmq` + per-call `hipMalloc`; 4 CTA barriers per 256-K) and the occupancy at the in-run clock (nthreads 128, 2 waves/CU, I=64, J=16; 544 CTA for N=17408 vs 58 slots; ~22 KB/CU needed in flight vs ~256 threads x a few loads — the structural shape of the 5.82 GB/s).
- **(i)** — step 2 (`docs/s5-2-run9-step2-deqkill-probe.md`): the dequant-ALU probe A/B (above) + the discrimination verdict.
- **The verdict** — guardrail 1 established (two named fixable causes: the dequant ALU chain — measured 22.1% of the step wall — and the serial non-prefetched 4B/1B load structure at 2 waves/CU — the dominant residual); guardrail 2 (format/structure-class limit) NOT established. No fix attempted (measure, not fix).

## Residues (banked, not gate-blocking)

- The **box-state lane's `s52r7-leg3.sh` wrapper stall**: the 64-token LEG3 leg completed (its log is complete: p50 1581.5, md5 `387b252b…`, the record class) but the wrapper hung in its post-leg epilogue (the `rocm-smi`/`fuser` BOXPOST call; the sampler's `kill` had not taken) and held the GPU lock for ~19 min, which timed out the WIP-SMOKE's first launch (the `flock -w 900` wait); the wrapper (PID 463987) was killed after the leg's data was verified complete — the box-state lane's driver will see the results in the leg log. The WIP-SMOKE re-launch then ran clean.
- The **qmm.hip content delta** between the first pull (00:21Z, 6993 lines, the file-vecdot inlined) and the settled state (8347 lines, md5 `4c550788…`, the file-vecdot in `mmq-vec-dot.cuh`; mtime 2026-11-28 18:29, predating the run-7 build): the as-run state on the record is the settled one (two md5 checks + a fresh scp agree); the probe was built from `cp -a` of the settled tree, so the A/B is the A/B of record.
- The **per-bucket attribution is proportional** (the 350 ms delta spread over the 408 KQLinear calls; ~17% of the GEMM_OTHER wall) — a per-bucket measured efficiency is the follow-up (the rocprofv3 face is broken on the box — the fleet-memory finding of record).
- The **artifact-tail rc=139 box-state window** and the **SYSFS sclk/mclk EBUSY face** stand as banked (the clean-exit variant was used for all run-9 legs; the dcefclk + busy framing carries the clock state).
