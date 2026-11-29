# T34XX DECODE-GAP L2 (helium): TERMINAL — rows_msg CODE-FIX LEG; KILL FACE 2 FIRED (PHASE-1): THE NAMED FIX (HOIST DEFAULT FLIP) IS FLAT IN ISOLATION AND E2E — NO BUILD, REPORT + NEXT CANDIDATES

2026-11-29. Box helium, leg on HSA agent 1 / rocm-smi GPU[0] (PCI 0b,
"AMD Radeon AI PRO R9700" gfx1201), serve on rocm-smi GPU[1] (PCI 0e)
untouched. HBM floor cited from L1-PRE (579.3–586.7 GB/s sustained class; NOT
re-measured this leg, per the contract). Base: fa50d8e (the L1b terminal).
Wheel under test: the d89 vehicle (libmlx.so md5 d89fe540817c454b138026a65ab1456d,
224,955,584 B; core md5 10c1b83112d5c85c9565def3a61c2dcc) — the L1b census
vehicle, GOOD class (arm A reproduced the banked ALLTOKS ref, §2). The ONE
permitted build was NOT spent (kill face 2, §1).

## 1. Verdict

- **Kill face 2 FIRED at Phase 1 (pre-build).** The named fix — flip
  `MLX_ROCM_QMV_ROWS_HOIST` to default-ON (opt out =0, the W1-FIX pattern) —
  was A/B'd on the d89 wheel in the isolated microbench (the G2 instrument,
  zero additional information obtainable from a build: the default-flip wheel
  runs the identical kernel, only the env default differs). Result: **hoist is
  flat-to-negative in isolation (−1% / −3%, two passes) and flat in-context
  (+0.3%, within noise)** (§4, §5). G2 (per-shape GB/s) FAILS by prediction;
  per the contract the leg routes to report + next candidates with NO build.
- Kill face 1 NOT triggered: isolated M=4 = 313.4 GB/s = **53.4% of floor
  (< 70%)** — not "sync-inflated" on that face. But the deeper data-derived
  re-scope fires instead (§6): the shape is **FMA-pipe bound at 77–90% of the
  FMA roofline**, so the memory-floor normalization is the wrong yardstick for
  M=4; no code fix can beat the FMA pipe (the FMA count M×N×K is fixed).
- The in-tree variant space (hoist / 3-wave M4PREF / mr3 M4ROWEXACT / per-row
  QMV_ROWS=0) is flat at ±3% in isolation, with the per-row path 2.0× slower
  (the W1-FIX rows_msg default-on is the big win, already in d89). The 4×
  redundant weight decode is real (Phase 0 disassembly) but its ALU cost is
  hidden by the FMA-bound pipe — hoist's VGPR 110 vs base 108 keeps it in the
  same occupancy class (§3).

## 2. Box discipline

- `gpu.lock` + `gauntlet-gpu-t3298.lock` FREE pre-session (mtime + `flock -n`),
  each session under ONE flock hold (WAIT-poll, 7th convention; trap
  'flock -u 9' EXIT), released on exit (microbench session 22:09:58Z →
  22:24:05Z; e2e A/B session 22:47:37Z → 22:50:02Z).
- Serve untouched: PIDs 425267 / 426079 alive pre and post, health 200 pre and
  post, 98% VRAM on GPU[1] throughout (use 94–100%).
- `HIP_VISIBLE_DEVICES=1` throughout; placement probe (2 GiB hold) before both
  e2e arms landed on LEG-G0 (Used Memory jump on GPU[0] only). Leg active
  clocks sampled during the microbench: sclk 2595–2637 MHz ramp, fclk 2016,
  mclk 1258 (the 1258 mclk boost class).
- Kernel file byte-identical: worktree (fa50d8e) md5 = box d89-tree md5 =
  222ff0fe7fb1e0223741d77eb5a9db6d.
- `/tmp` final state tracked: box `/tmp` clean of all l2 scratch at exit
  (`/tmp/l2-vgpr*` removed); container mlx72 `/tmp` clean of l2 scratch at
  exit; the d89 venv untouched (md5-ledgered pre/post, both sessions:
  d89fe540 / 10c1b831 invariant); all results under
  `/home/andryo/gauntlet-results/t34XX-decode-gap-l2-rowsmsg-code-fix/`
  (microbench{,-crashed-gs32}.log, microbench.py, e2e-ab.sh, e2e-arm{A,B}.log,
  alltoks_arm{A,B}_*.txt).

## 3. Phase 0 (CPU-side, container mlx72, hipcc 7.2.26015, gfx1201, NO GPU)

- Standalone harness compilation (kernel source byte-identical to the d89
  tree; clang-offload-bundle unbundle → llc gfx1201 → llvm-objdump):
  - base rows_msg kernel (bf16, 4-bit, WARPS=6 and WARPS=3): **maxV=108,
    maxS=38** (max register index as the VGPR proxy; ROCm 7.2 objdump emits no
    .amdgpu_target metadata — solid lower bound, typically within 0–4 of
    allocated)
  - hoist kernel (bf16, 4-bit): **maxV=110, maxS=42**; (f32, 4-bit) maxV=132;
    (bf16, 8-bit) maxV=99 vs base 92
  - **same occupancy class** (108 vs 110 → same wave-slot fit): the
    "16-accumulator register pressure" concern named in the M4PREF dispatch
    comment is NOT supported for the 4-bit instantiation. Hoist's win, if any,
    must be ALU-issue (4×→1× decode), not occupancy.
- The 4× redundant weight decode is confirmed in the base disassembly: the
  m-loop is partially unrolled (4 static blocks with an `s_cbranch_vccnz`
  runtime-M break); each m-block carries its own lshr/and decode sequence with
  NO CSE across m iterations — the runtime `if (m >= M) break` prevents the
  compiler from hoisting. (The kernel-file header comment "decoded ONCE per
  (column, k-tile)" describes the hoist variant, not the base — a
  documentation bug in-tree, named.)

## 4. Phase 1 — isolated microbench (d89 wheel, HVD=1, target shape
M=4, K=5120, N=17408, 4-bit affine group-64 transpose — the 27B
`nn.QuantizedLinear` op config; 20 warmup + 5 rounds × 500 async, median)

| variant | env | µs (2 passes) | GB/s | vs A |
|---|---|---|---|---|
| A base rows_msg (d89 default) | — | 160.6 / 159.4 | 313.4 / 315.7 | — |
| B **HOIST** | QMV_ROWS_HOIST=1 | 162.2 / 166.4 | 310.3 / 302.3 | −1% / −3% |
| C 3-wave (M4PREF) | QMV_ROWS_M4PREF=1 | 159.8 | 314.9 | +0.2% |
| D mr3 baseline (M4ROWEXACT) | QMV_ROWS_M4ROWEXACT=1 | 161.1 | 312.3 | −0.4% |
| E per-row (rows off) | QMV_ROWS=0 | 314.0 | 160.3 | −49% |
| F M=1 reference | — | 54.8 | 916.4 | — |

- **G2 gate: the fix (B) FAILS** — flat-to-negative in isolation, both passes.
- M=1 (F) = 916.4 GB/s = 1.56× floor: the isolated 500-op L2-hot loop inflates
  absolute GB/s (weights 44.6 MB vs ~32 MB L2 ≈ 72% hit) — the absolute
  isolated numbers are the L2-hot face; the census in-context 200.5 (0.344×)
  and 916-class M=1-in-context (0.958×, L1b) are the memory-bound faces.
- E (per-row) 2.0× slower than A: the W1-FIX rows_msg default-on is the
  standing win on this shape (already in d89).
- Row-parity data point (not a gate): per-row (E) row-0 = bit-exact vs the
  single-row op (maxdiff 0.0); the multi-row variants (A–D) show maxdiff
  0.000488 (a 1-ULP-class deviation from the strict bit-exact contract in the
  isolated probe) — the model stream is nonetheless bit-identical (§5).
  The G1 md5 is the real gate and it passes.
- FMA roofline (the load-bearing number): 11.13M FMA-instructions for the
  shape; 32 CU at the sampled active sclk 2.6 GHz → 133.5 µs roof; A = 160.6
  µs = **77% of FMA peak** (90% at the 2.016 GHz fclk sample). The kernel is
  FMA-pipe bound (or within 23% of it); the 4× decode ALU runs on the
  separate ALU pipe and is hidden — which is exactly why hoist (ALU saving,
  same occupancy) shows nothing.

## 5. e2e (in-context) A/B — the only measurement that could vindicate the
hoist mechanism (L2-thrash from the 4× redundant weight re-loads, 178 MB of
L2 demand per op in base vs 80 MB in hoist; invisible in the L2-hot
microbench)

- Arm A (base, the L1b OFFICIAL invocation verbatim, prewarm + 3 measured
  rounds): **42.27 / 42.41 / 42.43 t/s (median 42.41)**, TPK 3.625,
  D1/D2/D3 = 96.9 / 86.3 / 98.1, G1 canary **lossless 3/3** (ALLTOKS md5
  272fc82b41abcc5a2eab98c3a37d74f8 = the banked scope-pass ref, all measured
  rounds; prewarm e5e5802d = the census bank). The wheel is the GOOD class
  (NOT the w311b 30.88-t/s SLOW rebuild class; 42.41 = the 42.3 class top,
  vs the census 41.33 bottom face — same class).
- Arm B (arm A + QMV_ROWS_HOIST=1): **42.42 / 42.55 / 42.58 t/s (median
  42.55, +0.3%)** — within the arms' own run-to-run span (0.16 t/s each);
  D1/D2/D3 identical, ALLTOKS **bit-identical to the banked ref 3/3** (the
  isolated 1-ULP-class deviation does not propagate to the stream).
- e2e verdict: **the L2-thrash mechanism does not materialize in this
  battery either** — hoist is flat in both regimes. The default flip is
  lossless (bit-identical stream) but buys ≤0.3% t/s: a zero-risk, low-value
  option, not a fix.

## 6. Data-derived re-scope (the honest reading of the 0.344× figure)

- The M=4 shape is **compute-bound**: 77–90% of the FMA roofline in the
  isolated L2-hot regime; the in-context 200.5 GB/s (0.344× floor) decomposes
  into the FMA roofline (133–172 µs at 2.6–2.0 GHz) + L2-cold HBM streaming
  of the 44.6 MB weight stream + the t3316 sync-boundary measurement face.
  The memory-floor GB/s normalization is valid for memory-bound shapes (M=1:
  0.958× floor in-context) and is the wrong yardstick for M=4.
- **No code fix can close a gap that is 77–90% compute roofline.** The FMA
  count (M×N×K) is fixed; the in-tree variant space reshuffles ALU/LSU work
  around it (flat, §4). The GEMM-level e2e levers that remain: deeper HBM
  prefetch / better streaming overlap (a NEW kernel, a future leg) and
  non-GEMM e2e paths (attention / draft / sync).

## 7. Named next candidates (priority order)

1. **Re-scope the L2 yardstick** (data-derived, §6): stop normalizing the
   M=4 GEMM shapes to the HBM floor; report them as % of the FMA roofline
   (base already 77–90%). The M=4 "gap" is not a memory-code-fix candidate.
2. **Hoist default-flip as a lossless zero-risk option, NOT a fix** (bit-
   identical stream 3/3, +0.3% t/s, VGPR 110 same occupancy class): it may be
   folded into a future build leg for free, but it must not be scoped as the
   M=4 fix.
3. **A NEW streaming kernel** (prefetch-depth / HBM-overlap work for the
   L2-cold weight stream) is the only remaining GEMM-level e2e lever — a
   future leg with its own pre-registered face.
4. Standing risk for any future build leg on this box: the w311b SLOW-class
   confounder (db01952c 30.88 t/s + D3 collapse 98.1%→3.5%); the current
   d89 vehicle is GOOD class (this leg's arm A), but a future fixed-wheel
   leg must canary G1 (272fc82b 3/3) before any G3 claim.

## 8. Contract accounting

- Wall: Phase 0 (container compiles, no GPU) ~110 min; Phase 1 microbench
  session ~15 min + clock captures ~10 min; e2e A/B session ~3 min (model load
  12.6 s/round, 3 rounds); card ~30 min. **Total < 3.3 h effective; the ONE
  build slot was NOT spent (kill face 2).**
- G1 face: PASS (arm A lossless 3/3 vs the banked ref; prewarm e5e5802d
  identical). G2: FAIL (the fix, by pre-build prediction). G3 (e2e A/B proxy,
  run because it is the only measurement that could vindicate the fix): flat
  (+0.3%, within noise; stream bit-identical).
- No push to main (branch only, §9). The d89 venv untouched on exit; locks
  released; `/tmp` clean on both box and container; serve healthy on exit.

## 9. Check lines

- Branch `t34XX-decode-gap-l2-rowsmsg-code-fix` from fa50d8e; card committed
  on the branch; branch pushed to the mirror (origin bare + gh). No build, no
  new venv, no main push.
- persona 0, wrap 0 (flowing, one paragraph per line), format clean
