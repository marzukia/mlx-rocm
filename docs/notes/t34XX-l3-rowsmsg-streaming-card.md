# T34XX DECODE-GAP L3b (helium): CONTINUATION — rows_msg STREAMING-KERNEL CODE-FIX LEG; SALVAGE VERDICT + RESUME (t3673 T22 mechanical death)

2026-11-30. Box helium, leg on HSA agent 1 / rocm-smi GPU[0] (PCI 0b,
"AMD Radeon AI PRO R9700" gfx1201), the GPU[0]-pinned 27B decode lane; the
serve lane moved to hydrogen mid-leg (the op's pool->hydrogen switch that
killed t3673 mechanically at 02:53Z, T22 class), so the box is dev-only for
this leg: no vLLM touches, nothing to protect on GPU[1] (PCI 0e). Base:
main 3e84320e (the mirror; the on-box build base is the lane worktree at
2add222 = the d89 source state, byte-identical vendor files verified).
Wheel under test after the Phase-2 build: d89 wheel unpacked + libmlx.so
swapped from the fresh build (the w311 repack pattern; the vehicle venv
keeps d89fe540/10c1b831 at PRE/POST/EXIT — the PYTHONPATH-stage "new venv"
of the L2 class, the record path byte-identical at exit). Contracts: the
L3 contract (https://drop.junkyard.sh/368de267a2401e3e1925e930.html, binds
verbatim) + the continuation contract
(https://drop.junkyard.sh/ab3f9be98bf7d21b452c48d9.html, this run).

## 1. Salvage verdict (leg 0 — what t3673 left, what must be re-run)

t3673 ran 3h07m (23:46:15Z -> 02:53:22Z) and DIED MECHANICALLY: the pool
model serve (the box card) went down mid-run in the op's pool->hydrogen
switch, the session record ends in repeated "Connection error."
(02:53:06/10/18Z) -> exit-1, trigger empty-final, no verdict, nothing
committed or pushed (head stayed at base 3e84320e). T22 mechanical class
(like t3648) — NOT a measured FAIL. Salvage sources: the worktree
/srv/fleetwork/work/3673 (clean at base), its .fleetwork/session.jsonl
(579 events, the full transcript incl. 4 compactions), and the box residue
(enumerated below). VERDICT: Phase 0 + Phase 1 RECOVERED (cited); Phase 2
NOT RECOVERED (died mid-build at a root-caused, one-line fix).

RECOVERED — Phase 0 (off-box, 23:47-00:47Z, session.jsonl t80-t150):
the mechanism read (qmv_rows_msg_kernel.hip full, the qmm.hip dispatch
4240-4380, the doc-bug line refs pinned); the streaming design spec —
double-buffered weight-tile prefetch, the row-exact argument, the FMA-count
invariance (BOX-ENGAGEMENT say t152, 00:47:16Z); the bubble-census plan
(L2-hot vs L2-cold isolated + the 236.1us in-context reproduction, the K2
decision rule); P1 off-box: amdgpu carries NO compile-time CU constant for
gfx1201 (HW IP discovery), plus the off-box MIOpen DB-naming signal
(Kruk2/jasna R9700 doc, gfx120140 = 64 CU class, a different bin) flagged
against the lane 32-CU record. The design is REALIZED as the committed
kernel — on-box l3-tree commit aab450b (203 insertions, qmm.hip +30/-2,
qmv_rows_msg_kernel.hip +175, the streaming kernel + the dispatch + the
opt-in env MLX_ROCM_QMV_ROWS_STREAM=1 DEFAULT OFF), diff banked in this
branch byte-identical (base files md5-verified equal: qmm.hip e18c87c7,
kernel 222ff0fe at both 2add222 and main 3e84320e).

RECOVERED — P1 (CU-count named source, on-box, session.jsonl t159-t237):
three-way resolution, relayed 01:50:39Z. (1) the vehicle 10.1-userland
wheel bind-time KFD query: cus=32 (the census log FACE-A line "[mlx-rocm]
bound HIP device 0: gfx1201 ... cus=32"); (2) the hardware FMA-peak
capacity probe (chain-6f hipcc, card0, in-run sclk sampling): sustained
2905.7 GFMA/s @ DPM 3282-3319 MHz, W=16384 saturation curve flat
W=16..512 / step at W=1024 = 32 parallel waves -> CU 32.06 at 2.83 GHz
actual (64 CU would need 1.4 GHz actual — implausible); (3) rocminfo
(ROCk 1.18 userland) says 64 = the userland marketing table, overridden
by the on-box KFD/runtime view; the jasna 64-CU signal = a different R9700
bin. VERDICT: the lane 32-CU record CONFIRMED; the 82-84% band is citable
with the per-round P2 windows. The 40-CU sensitivity (66.7%) is moot.

RECOVERED — Phase 1 (on-box census, d89 wheel, ONE lock hold
02:11:53Z -> 02:14:06Z, NO build; census log
/home/andryo/gauntlet-results/t34XX-decode-gap-l2-rowsmsg-code-fix/l3-census.log,
Phase-1 TERMINAL say t278 02:18:47Z):
- G1 canary PASS (MANDATORY before any G3 claim): ALLTOKS C_2/C_3/C_4 =
  272fc82b41abcc5a2eab98c3a37d74f8 3/3 = the banked L1 scope-pass ref;
  prewarm e5e5802d (the degenerate-start class, identical across the
  sessions); venv byte-identical PRE=POST; serve 200 both ends.
- FACE-A (L2-hot isolated, the L2 microbench verbatim, d89): 159.4 us
  (315.6 GB/s; the L2 record 160.6 reproduced -0.8% cross-session),
  MAXDIFF-VS-DEQUANT 1.504533 = L2 verbatim, ROW0-PARITY-MAXDIFF 0.000488
  = the pre-existing d89 rows-vs-per-row state; M=1 parity ref 54.9 us
  (913.8 GB/s eff, the conservative-pattern NOTE stands).
- FACE-B (full HBM contention, a concurrent 2GiB streamer): 443.8 us =
  2.78x the isolated — the base kernel IS contention-sensitive (the
  streaming design's target, directly demonstrated); P2 window 3264-3319
  MHz (sustained face).
- FACE-C (in-context, the L1b OFFICIAL invocation verbatim, d89):
  42.18 / 42.19 / 42.27 t/s = the banked 42.41-42.45 class (60.0-60.2% of
  the 70.21 anchor), TPK 3.625, D1/D2/D3 96.9/86.3/98.1; P2 window
  median 2674 MHz min 54 max 3227 (the bursty-DPM ramp class; the
  post-ramp decode window median 3064; the e2e reference clock state =
  the 2385-median sustained face per the L1b card, NOT the bursty ~2.6).
- K2 RULING (pre-registered): CLEARED — the in-context gap vs the
  isolated face (+48%, 76.7 us over 159.4) is partial-contention +
  sync(13.3 us) + DPM class, far below the 284.4 us full-contention
  degradation (443.8 - 159.4) — the stalls ARE HBM-stream class, the
  design case stands, the build is green-lit (no re-scope, no K2).
- BASE efficiency (the FMA-ROOFLINE yardstick, clock-normalized,
  machine-capacity-anchored): 356.5e6 FMA / 159.4 us = 2237 GFMA/s
  achieved = 77.0% of the sustained 2905.7 GFMA/s machine capacity; at
  the 2.616 GHz sampled P2 window = 83.5% — the WAVE-21 82.2-84.2% band
  reproduces.

NOT RECOVERED — the sustained-clock isolated baseline P2 window:
FACE-A ran as the 2s burst right after idle (P2 samples 0 -> 1227 MHz at
the boundaries only; the in-run window was not captured). Per the
continuation contract the cheap part is re-run (leg 1, ~15-min class):
the isolated M=4 face re-measured at the sustained clock state with the
P2 window captured in-run (back-to-back runs, the measured runs after a
warm-up run, the sustained class verified from the window samples).
Everything else in Phase 1 is banked above and NOT re-derived.

NOT RECOVERED — Phase 2 (the build + the A/B): t3673 engaged the build at
02:34Z (l3-tree worktree @ 2add222, branch t34XX-l3-rowsmsg-streaming,
commit aab450b; container mlx72l3, cmake 3.28.3 installed to match the
proven mlx72 container). Five sequential build failures were
root-caused as the leg ran: (1) nohup quoting broke the first launch;
(2) the fresh container lacked cmake (apt-installed); (3) the
std::ldexpf c++ error = the 2add222 tree's extra mlx_rocm target (the
proven wheel builds never compile it — the proven builds configure the
VENDOR tree, verified CMAKE_HOME_DIRECTORY=/work/vendor/mlx-rocm-upstream
in the restamp/t3339kg/t3357 caches); (4) the 2add222 top-level
CMakeLists is a 94-line wrapper with no `mlx` target (the vendor
CMakeLists has add_library(mlx) at line 154) -> make mlx on the vendor
configure; (5) THE DEATH CAUSE: cmake RC=1 "source directory
/work/vendor/mlx-rocm-upstream does not appear to contain
CMakeLists.txt" — the vendor CMakeLists.txt is an UNTRACKED local file in
the lane tree (a byte-identical copy of the tracked
CMakeLists.upstream.txt, verified diff-empty + the 2add222 tracked
CMakeLists.upstream.txt == the lane working copy); the clean 2add222
worktree carries only the .upstream copy. THE FIX (identified at t278,
applied in leg 2): cp CMakeLists.upstream.txt CMakeLists.txt in the
l3-tree vendor dir, then re-run the already-fixed l3-build-run.sh
(cmake -S vendor tree -B build/a0ctl, flags verified equal to the proven
restamp cache: OpenBLAS / gfx1201 / /opt/rocm / SHARED_LIBS ON /
PYTHON_BINDINGS OFF / TESTS+EXAMPLES+BENCHMARKS OFF).

Box residue at salvage (read 03:09Z): l3-tree worktree intact at aab450b
(+ untracked tld.cpp scratch, removed at exit);
/home/andryo/gauntlet-results/t34XX-l3-rowsmsg-streaming/ = build.log,
build-rc.txt, nohup.log, l3-build-run.sh (fixed), l3-repack.sh, l3-g1.sh,
l3-g2.sh, l3-g3.sh (the A/B harness, written but never run);
/home/andryo/gauntlet-results/t34XX-decode-gap-l2-rowsmsg-code-fix/ =
l3-census.log (complete), l3-census.sh, l3-faceC.log, alltoks_C_*;
/home/andryo/gauntlet-results/t34XX-decode-gap-l1b-per-shape-ms/ = the
INSTR vehicle (t3316_wrap.py + the 85e06ea8 delta = the 236.1 us
per-op sync-boundary face) + place-probe.py (the 2GiB placement probe);
docker mlx72l3 (build) + mlx72 (proven, 8d) up; venv d89fe540817c454b...
/ 10c1b83112d5... intact; gpu.lock FREE (the census trap-released at
02:14:06Z); the pool serve PIDs 425267/426079 GONE (the switch), vLLM
container Exited(137), both GPUs 0% idle at salvage; /tmp residue =
fmapk*/fmapd/fmapc/fmapo probes + cuquery + al3.sh (cleaned at exit).

## 2. Box discipline (this leg)

One lock hold per GPU section: /home/andryo/gpu.lock (flock, trap
release) + the gauntlet-gpu-t3298.lock FREE pre-check, per the L3
contract verbatim (the gpu.lock.0 of the dispatch = this per-card lock
for the GPU[0]-pinned lane; the file on this box is gpu.lock — the L3
contract's named lock — and it is the one every salvaged script holds).
Serve check degrades to the recorded fact (the pool serve moved to
hydrogen; no 425267/426079, health probe expected 000; GPU[1] band =
0% use / 0% VRAM pre and post, no vLLM container started). The 2 GiB
placement probe (place-probe.py) before every official GPU section,
ALLOC-OK/FREE-OK + the LEG-G0-only landing. The venv md5 ledger
(d89fe540817c454b138026a65ab1456d / 10c1b83112d5c85c9565def3a61c2dcc)
PRE/POST/EXIT invariant (the stage pattern never writes the record
path). The P2 per-round clock sampler (pp_dpm_sclk + pp_dpm_mclk, card0,
2s cadence) in every G2 face. /tmp clean at exit (fmap*/cuquery/al3.sh +
the l3 scratch); l3-tree tld.cpp removed; the box exit state byte-
identical to the salvage read above (residue dirs, container set, locks,
venv).

## 3. Phase 0 (banked from t3673; see §1)

The mechanism read + the design spec + the P1 off-box sources are
RECOVERED and banked in §1. The design, as realized in commit aab450b:
(a) the per-column 16B weight tile is loaded ONCE per (c, k-tile) and
shared across all M rows (the base re-loads it once per m: 4x -> 1x);
(b) the NEXT k-tile's c-tiles are software-pipelined into a register
double buffer (the mr3_pref x-tile idiom transposed to the weight
stream — while the current k-tile's decode + FMA runs, the next k-tile's
HBM loads are in flight). FMA count + per-row order INVARIANT (the
row-exact contract): re-verified source-line by source-line in this
leg — the per-(m,c) la chain is the SAME q-major/j-minor 32-FMA over the
SAME decoded values (the same ws[4] inline shift+mask+cvt chain, the
t1281 codegen-safe form; the tile bytes are bit-identical: same address,
same 16B, only the load time and the m-deduplication differ), same s/b
scalar loads, same x-tile load + lx chain (base verbatim, the F3-M4X
has_bias-only lx audit preserved), same `acc[m][c] += s*la + b*lx`
update, same 5-stage __shfl_down reduction, same T cast. Grid/block
unchanged (the 6-wave 24-col block of record; the stream arm forces
rw=6 so the block split stays off in this arm — the A/B is the
streaming pipeline only). Register cost: base ~100 VGPRs + the double
buffer 2 x BN x 16B = 32 VGPRs ~= 132 — the 1-wave/slot occupancy DROP
vs the base 2-wave/slot band is the named codegen risk of the design
(128 VGPR/wavefront is the slot line); the mr3_pref 64-VGPR-buffer
precedent compiles clean on this toolchain; G2 measures the wall
either way. Dispatch (qmm.hip): the use_stream static (env
MLX_ROCM_QMV_ROWS_STREAM, DEFAULT OFF — the base rows_msg kernel runs
verbatim when unset), the LAUNCH_QMV_ROWS_MSG_S macro + the
use_stream-first branch in LAUNCH_QMV_ROWS_MSG_GS, the #undef after the
use site. Ride-along doc fixes (WAVE-21 F4, comment-only, same commit
class, G1 binds): the kernel header register-estimate line (wn[8] ->
the t1281 ws form + v4[8], ~= 104 VGPRs), the kernel header stale
"DEFAULT OFF" dispatch line (DEFAULT ON since W1-FIX), the qmm.hip
t1253 extension comment stale "DEFAULT OFF" line (same fix).

## 4. Phase 1 faces (banked; leg-1 re-run DONE)

Banked as measured in §1 (the census log + the Phase-1 TERMINAL say).
Leg-1 re-run — the sustained-clock isolated M=4 baseline (d89 wheel, NO
build, ONE lock hold, GPU[0]; the P2 window captured in-run):
- Run 2 (8 back-to-back L2 vehicle runs, the 3s-gap class): 159.1-159.6
  us across R1-R8 (the warm R5-R8 = 159.2/159.2/159.2/159.4); the P2
  samples report DPM level 1 (0.5-1.2 GHz) throughout — the sysfs DPM
  state lag class (the reported state, not the actual boost frequency).
- Run 3 (ONE process, a continuous 120 x 500-op loop — this leg's own
  vehicle microbench-sustained.py (md5 b52b28108ea2ab7154b8fd9d278e9e56,
  ledgered in the run log; the op call + seed-0 tensors verbatim from
  the L2 microbench.py, md5 4ec543f344474a38e9b9d31c99822329): **159.9 us (349.5 GB/s),
  the median of the middle rounds R30-R120; 159.6 us all-rounds
  median; the per-round wall stable across the whole 12 s continuous
  load (round 120 = 160.4 us)**; the P2 window shows DPM committing to
  **sclk 2913-2926 MHz (level 1) held across the continuous window** —
  the sustained state for this mixed FMA+HBM workload (the pure-FMA
  capacity probe commits 3.28-3.30 GHz; this shape does not).
- RULING: the isolated face is **clock-class-invariant (159.1-159.9 us,
  ±0.4%, across the 2.6-3.3 GHz class)** — the L2 burst face, the
  census FACE-A, and the run-3 sustained face are the same number; the
  reported DPM state lags the actual boost (the time-invariance is the
  evidence: an FMA-bound kernel cannot hold 159 us at a reported 0.5-
  1.2 GHz). The Phase-1 (a) requirement ("the baseline not sampled in
  the ramp class") is met by the run-3 committed window 2.91-2.93 GHz.
- EFFICIENCY AT THE COMMITTED WINDOW (2.92 GHz): 356.5e6 FMA / 159.9 us
  = 2229.5 GFMA/s achieved = 86.3% of the clock-scaled measured
  machine capacity (2583 GFMA/s, the 2905.7 @ 3282 MHz anchor scaled) =
  74.5% of the theoretical roof (2990 GFMA/s; roof 119.2 us). The
  WAVE-21 82.2-84.2% band (theoretical roof at the 2.595-2.637 GHz
  sampled window, 133.5 us roof / 159.4-160.6 us measured) reproduces
  at its stated window; at the run-3 committed 2.92 GHz window the
  theoretical-roof efficiency is 74.5% (the roof drops 15.6% faster
  than the wall — the clock-invariant component = the HBM stream +
  overlap gap, the streaming design's target: 55.8 MB traffic at
  349.5 GB/s = 159.6 us of pure-stream class vs 95.9 us at the 579.3-
  586.7 GB/s L1-PRE floor).
- Placement probe (run 3): LEG-G0 only (VRAM 7% mid-hold -> 0% post-
  free), ALLOC-OK / FREE-OK, rc=0. MD5 ledger d89fe540 / 10c1b831
  invariant PRE/POST both run 2 and run 3; lock trap-released.

## 5. Phase 2 (ONE build + the A/B; leg 2)

Build env fights (the K4 watch; all root-caused, none design-class):
the fresh mlx72l3 container (rocm/dev-ubuntu-24.04:7.2) lacked, in
sequence: cmake (apt 3.28.3, the proven version); the BLAS dev set
(libopenblas0-pthread alone = only the versioned .so.0, the
unversioned libopenblas.so the FindBLAS check needs comes from
libopenblas-dev, + liblapack3/liblapack-dev — the proven mlx72 apt set
mirrored); git (the gguflib/fmt/json FetchContent clones); the 8 ROCm
apt packages the proven container carries (rocblas hipblaslt
hipblas-common hiprand rocprim rocroller rocthrust rocwmma — the
/opt/rocm/lib/cmake set now byte-identical by package list); the two
untracked lane-local build files (vendor CMakeLists.txt = the tracked
CMakeLists.upstream.txt copy, verified; mlx.pc.in = the lane's 255 B
untracked config-file template, copied); the flag-name typo in the
t3673 build runner (-DBUILD_TESTS=OFF -> the proven
-DMLX_BUILD_TESTS=OFF, the option default ON = the add_subdirectory
(tests) on a missing dir); and the baked-in shim: the vendor build
rule (mlx/backend/rocm/CMakeLists.txt:250, tracked at 2add222)
force-includes /tmp/hipblas-shim/cccl_shim.h + -I/tmp/hipblas-shim and
the CCCL tree resolves from the hand-installed /usr/local/include
(thrust/rocprim/hip/hipblas + cccl_shim.h) of the proven container —
both mirrored into mlx72l3 byte-identical (the shim cccl_shim.h md5
38b5bf51bbe8bc3838ad9c2bb6c417b0 in the host /tmp and in the proven
container; a build-only macro prelude, no kernel semantics change, G1
binds). Build #8 (03:44Z) = the first compile: cmake RC=0, the HIP
make proceeding with zero errors (the mmq.cuh:1087 loop-unroll
warning = the known benign class).

Harness ledger (this leg's additions over the t3673 scripts, all
mechanical): l3-repack.sh unzip -> python-zipfile (the box has no
unzip; the d89 wheel at stepA-forensics-tmp/wheel.whl verified =
md5 4e1249696e94a81057485f52d85e71bf containing libmlx.so d89fe540 +
core 10c1b831, the t3317dev3 dist-info); l3-g2.sh P1 cu-probe = the
soname list (libamdhip64.so.7 class, the host userland has no
unversioned symlink); the INSTR per-op face (l3-instr.sh, new): the
L1b t3316 vehicle verbatim (l1b_wrap.py a9afbcda + t3316prof.py
85e06ea8 = the banked 236.1 us per-shape table mechanism) on the new
wheel, ARM N (no stream env, the tree-equivalence per-op control) +
ARM S (STREAM=1, the fix), 1 measured round + prewarm each, the
target row = gemm_shape["verify|4|5120|17408"] ([total_ms, n_ops] =
the 3869.05/16384 = 236.1 us banked face), the P2 windows in-run,
the ALLTOKS stream identity gate on both arms.

[TO BE FILLED — build state, the repack ledger, G1 3/3, G2 per-shape
faces + P2 windows, G3 e2e A/B, the INSTR per-op in-context face on the
fix arm (the 236.1 us class, the K1 input), the d89 EXIT restore, the
K1-K4 rulings.]

## 6. The fix number (the report lead; leg 3)

[TO BE FILLED — per-shape face after fix vs the FMA roofline AT THE
SAMPLED WINDOW (P2) + e2e t/s after fix vs the 70.21 anchor (the
42.45 = 60.4% banked face); K1: post-fix in-context dominant-shape wall
>180 us OR t/s <45 = the streaming leg VOID -> the next named candidate
is launch-batching (613 ops/step, +2-4% class), NO second streaming
build in this leg.]

## 7. Check lines

- Branch `t34XX-decode-gap-l3-rowsmsg-streaming` from main 3e84320e; the
  card committed on the branch PER LEG GROUP (leg 0 salvage / leg 1
  Phase-1 re-run / leg 2 build + A/B / leg 3 terminal) — the T22
  countermeasure binds: a clean death must not orphan the work again.
- The fix code in this branch = on-box l3-tree aab450b + the ride-along
  doc fixes (committed on the box branch in the same class before the
  build, so the built lib == the card-branch tree).
- persona 0, wrap 0 (flowing, one paragraph per line), format clean.
