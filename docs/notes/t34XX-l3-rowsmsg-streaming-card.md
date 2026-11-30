# T34XX DECODE-GAP L3b (helium): TERMINAL — rows_msg STREAMING-KERNEL CODE-FIX LEG; THE FIX NUMBER −6.3% ISOLATED (161.2 -> 151.1 us), G1 BREAKS ON THE NEW WHEEL (S0 PREWARM FAULT, ARTIFACT-ANCHORED), K3 EXCLUDES THE E2E ARMS; CONTINUATION OF t3673 (T22 mechanical death)

2026-11-30. Box helium, leg on HSA agent 1 / rocm-smi GPU[0] (PCI 0b,
"AMD Radeon AI PRO R9700" gfx1201), the GPU[0]-pinned 27B decode lane;
the serve lane moved to hydrogen mid-leg (the op's pool->hydrogen switch
that killed t3673 mechanically at 02:53Z, T22 class), so the box is
dev-only for this leg: no vLLM touches, nothing to protect on GPU[1]
(PCI 0e). Base: main 3e84320e (the mirror; the on-box build base is the
lane worktree at 2add222 = the d89 source state for the rows_msg
dispatch, byte-identical vendor files verified). Wheel under test after
the Phase-2 build: d89 wheel unpacked + libmlx.so swapped from the
fresh build (the w311 repack pattern; the vehicle venv keeps
d89fe540/10c1b831 at PRE/POST/EXIT — the PYTHONPATH-stage "new venv" of
the L2 class, the record path byte-identical at exit). Contracts: the
L3 contract (https://drop.junkyard.sh/368de267a2401e3e1925e930.html,
binds verbatim) + the continuation contract
(https://drop.junkyard.sh/ab3f9be98bf7d21b452c48d9.html, this run).

## 1. Verdict (the report leads with the fix number)

- THE FIX NUMBER (isolated per-shape face, the G2 gate, same session,
  new wheel 0c3d4eef, GPU[0], the L2 microbench verbatim,
  M=4 K=5120 N=17408): base rows_msg (arm A, no env) **161.2 us** ->
  streaming arm S (MLX_ROCM_QMV_ROWS_STREAM=1) **151.1 us** =
  **−10.1 us = −6.3%** (inside the contract's own +5-10% prediction
  band). The hoist control (arm H, the L2-flat verdict) reproduces:
  166.6 us = +3.4% vs arm A (flat-to-negative class, as L2 ruled).
  M=1 parity ref 55.9 us. The row-exact contract HOLDS IN THE BUILD:
  MAXDIFF-VS-DEQUANT 1.504533 + ROW0-PARITY-MAXDIFF 0.000488
  bit-identical across all four arms = the d89 census values verbatim.
- THE FMA-ROOFLINE YARDSTICK at the committed sustained window (the
  leg-1 run-3 class, sclk 2913-2926 MHz level-1 held over the
  continuous 12 s load; the theoretical 1024 FMA/clk = 32 CU x 16 x 2):
  arm A 2211.6 GFMA/s = 73.9% of the theoretical roof (2990.7 GFMA/s;
  roof 119.5 us) / 85.4% of the clock-scaled measured capacity (2590
  GFMA/s, the 2905.7 @ 3282 MHz anchor scaled); arm S 2359.4 GFMA/s =
  **78.9% of the theoretical roof / 91.1% of the capacity-scaled
  anchor** (+5.0pp theoretical / +5.7pp capacity over arm A). The
  WAVE-21 82.2-84.2% band (theoretical roof at the 2.595-2.637 GHz
  sampled window) reproduces at its stated window for the d89 base
  (83.8% at 2.616 GHz); at the committed 2.92 GHz window the base is
  74.5% theoretical (the roof drops 15.6% faster than the wall — the
  clock-invariant component = the HBM stream + overlap gap, the
  streaming design's target).
- E2E (K1 face): NOT CLAIMABLE on the new wheel — G1 breaks (below);
  the d89 baseline face stands as the same-box control (42.16 t/s,
  04:38Z, the banked 42.41-42.45 class = 60.4% of the 70.21 anchor).
- G1: FAIL on the new wheel, both arms. The deterministic prewarm
  memory fault (HSA_STATUS_ERROR_MEMORY_FAULT, S0 class): arm S 2/2
  (G1 attempt 1 + the mechanical re-fire), arm N 1/1 (the same wheel,
  NO stream env). The faulting kernel + geometry are the A2/D2
  forensics signature verbatim: mul_mat_q<(ggml_type)12, 128, false,
  (ggml_prec)30, false>, grid [128,640,1], workgroup [32,8,1],
  private_seg 304, group_seg 57856, on the MTP 4-bit draft-head
  stage4k path ([stage4k] mmq-launch smem=57856) during prewarm,
  BEFORE any measured round. The new wheel also carries a 2add222
  tree-state delta the d89 wheel does not: the 47-49k-line [t4r]
  prewarm tree trace (d89 = 0 lines). The d89 control on the CURRENT
  box (post pool->hydrogen switch) is CLEAN: rc=0, 42.16 t/s, 0
  faults, alltoks prewarm e5e5802d + measured 272fc82b41abcc5a2eab98c3a37d74f8.
  The box state is therefore EXCLUDED as the fault owner (the D2
  ruling pattern); the fault is ARTIFACT-ANCHORED to the 2add222-
  based rebuild class — the exact standing risk L2 card candidate 4
  pre-registered ("a future fixed-wheel leg must canary G1
  (272fc82b 3/3) before any G3 claim"; the A2 terminal: B3
  artifact-anchor, the 11-21 state does not byte-reproduce from the
  2add222 git tree). The streaming kernel is EXONERATED: the fault
  fires identically without the stream env (arm N), and the faulting
  path (draft-head stage4k) is not the rows_msg dispatch.
- K3 FIRED (the hard gate): any arm that breaks G1 = excluded from
  ranking — the new-wheel arms (S and N) are excluded from the e2e
  ranking. G3 (the e2e A/B) and the INSTR in-context wall (the K1
  input) are both NOT RUN for the new wheel: G1/G1N ARE the G3 arm C/S
  results (same verbatim invocations), and the INSTR vehicle shares
  the faulting prewarm phase — running them would only re-record the
  same fault.
- K1: NOT EVALUATED on its own face (the post-fix in-context dominant-
  shape wall + e2e t/s are unavailable — the deterministic prewarm
  fault precedes the measured rounds). The isolated delta (−6.3%) is
  inside the prediction band, but K1 is defined on the in-context
  face; per the contract tail, NO second build on the streaming design
  in this leg — the next named candidate on a G1-passing wheel is
  launch-batching (613 ops/step, +2-4% class) ONLY if the streaming
  e2e face lands >180 us OR t/s <45.
- K2: CLEARED (Phase 1, banked — the bubble census is HBM-stream
  class). K4: fired co-terminally with K3 (the build fights exceeded
  the budget: 8 root-caused env gaps + the artifact-anchor prewarm
  fault class; the card lands the Phase-0/1 state + the fix-number
  faces + what is owed, per the K4 face).

## 2. Box discipline (this leg)

One lock hold per GPU section: /home/andryo/gpu.lock (flock, trap
release — the gpu.lock.0 of the dispatch = this per-card lock for the
GPU[0]-pinned lane; the file on this box is gpu.lock, the L3
contract's named lock, the one every salvaged script holds) + the
gauntlet-gpu-t3298.lock FREE pre-check; holds: leg-1 face runs
(03:22:36/03:26:3x/03:28:4x -> trap-released), G1 attempts
(04:28:10, 04:41:xx), G1N (04:43:xx), G2 (04:52:56 -> 04:53:06), the
d89 control (04:38:08 -> 04:39:12); all FREE at exit (verified
flock -n 04:5xZ). Serve check degrades to the recorded fact (the pool
serve moved to hydrogen; no 425267/426079, health probe 000, recorded
in the serveled sections); GPU[1] band = 0% use / 0% VRAM throughout,
no vLLM container started. The 2 GiB placement probe (place-probe.py)
before the leg-1 face sections: LEG-G0-only landing (VRAM 7% mid-hold
-> 0% post-free), ALLOC-OK/FREE-OK. The venv md5 ledger
(d89fe540817c454b138026a65ab1456d / 10c1b83112d5c85c9565def3a61c2dcc)
PRE/POST/EXIT invariant (the stage pattern never writes the record
path — verified at exit 04:5xZ). The P2 per-round clock sampler
(pp_dpm_sclk + pp_dpm_mclk, card0, 2s cadence) in every G2 face + the
leg-1 runs (the DPM state reporting lag is the named artifact — the
sysfs DPM level lags the actual boost; the time-invariance across the
2.6-3.3 GHz class is the evidence, §5). /tmp clean of all leg scratch
at exit (host: l3b-sync/hbstage/inc72*/l3b-lapacke*/lapack.h.proven/
blas-test*/blastest/d89ctl_alltoks*/fmap*/cuquery*/al3.sh/l3-
stream-kernel.hip/l3-dispatch-edit.py removed; the t3673 probe
residue removed too; /var/tmp/ldextra removed; containers: the
build-test scratch removed, mlx72l3 /tmp = only the required
hipblas-shim). The lane tree (/home/andryo/mlx-rocm-dev) work files
untouched (83-line porcelain manifest, no l3 entries); one metadata
restoration: .git/index + objects subdirs were root-owned (prior-leg
docker-exec residue, the A2 EACCES-class note) — chown 1000:1000 via
the root-in-container mlx72 so the l3-tree worktree could commit;
no lane-repo content change (the l3-tree commits live on the
t34XX-l3-rowsmsg-streaming branch of the shared object DB).

## 3. Salvage verdict (leg 0 — what t3673 left, what was re-run)

t3673 ran 3h07m (23:46:15Z -> 02:53:22Z) and DIED MECHANICALLY: the
pool model serve (the box card) went down mid-run in the op's
pool->hydrogen switch, the session record ends in repeated
"Connection error." (02:53:06/10/18Z) -> exit-1, trigger empty-final,
no verdict, nothing committed or pushed (head stayed at base
3e84320e). T22 mechanical class (like t3648) — NOT a measured FAIL.
Salvage sources: the worktree /srv/fleetwork/work/3673 (clean at
base), its .fleetwork/session.jsonl (579 events, the full transcript
incl. 4 compactions), and the box residue (enumerated in the leg-0
card commit f09bb27). VERDICT: Phase 0 + Phase 1 RECOVERED (cited);
Phase 2 NOT RECOVERED (died mid-build at a root-caused, one-line fix).

RECOVERED — Phase 0 (off-box, 23:47-00:47Z, session.jsonl t80-t150):
the mechanism read (qmv_rows_msg_kernel.hip full, the qmm.hip
dispatch 4240-4380, the doc-bug line refs pinned); the streaming
design spec — double-buffered weight-tile prefetch, the row-exact
argument, the FMA-count invariance (BOX-ENGAGEMENT say t152,
00:47:16Z); the bubble-census plan (L2-hot vs L2-cold isolated + the
236.1us in-context reproduction, the K2 decision rule); P1 off-box:
amdgpu carries NO compile-time CU constant for gfx1201 (HW IP
discovery), plus the off-box MIOpen DB-naming signal (Kruk2/jasna
R9700 doc, gfx120140 = 64 CU class, a different bin) flagged against
the lane 32-CU record. The design is REALIZED as the committed kernel
— on-box l3-tree commit aab450b (203 insertions, qmm.hip +30/-2,
qmv_rows_msg_kernel.hip +175, the streaming kernel + the dispatch +
the opt-in env MLX_ROCM_QMV_ROWS_STREAM=1 DEFAULT OFF), diff banked in
this branch byte-identical (base files md5-verified equal: qmm.hip
e18c87c7, kernel 222ff0fe at both 2add222 and main 3e84320e).

RECOVERED — P1 (CU-count named source, on-box, session.jsonl
t159-t237): three-way resolution, relayed 01:50:39Z. (1) the vehicle
10.1-userland wheel bind-time KFD query: cus=32 (the census log
FACE-A line "[mlx-rocm] bound HIP device 0: gfx1201 ... cus=32");
(2) the hardware FMA-peak capacity probe (chain-6f hipcc, card0,
in-run sclk sampling): sustained 2905.7 GFMA/s @ DPM 3282-3319 MHz,
W=16384 saturation curve flat W=16..512 / step at W=1024 = 32
parallel waves -> CU 32.06 at 2.83 GHz actual (64 CU would need 1.4
GHz actual — implausible); (3) rocminfo (ROCk 1.18 userland) says 64
= the userland marketing table, overridden by the on-box KFD/runtime
view; the jasna 64-CU signal = a different R9700 bin. VERDICT: the
lane 32-CU record CONFIRMED. (The G2 harness cu-probe
hipDeviceGetAttribute returns CU_COUNT=0/RC=0 on this userland — a
degenerate enum index, not a CU reading; the three-way above stands.)

RECOVERED — Phase 1 (on-box census, d89 wheel, ONE lock hold
02:11:53Z -> 02:14:06Z, NO build; census log
/home/andryo/gauntlet-results/t34XX-decode-gap-l2-rowsmsg-code-fix/l3-census.log,
Phase-1 TERMINAL say t278 02:18:47Z):
- G1 canary PASS (MANDATORY before any G3 claim): ALLTOKS C_2/C_3/C_4
  = 272fc82b41abcc5a2eab98c3a37d74f8 3/3 = the banked L1 scope-pass
  ref; prewarm e5e5802d; venv byte-identical PRE=POST; serve 200 both
  ends.
- FACE-A (L2-hot isolated, the L2 microbench verbatim, d89): 159.4 us
  (315.6 GB/s; the L2 record 160.6 reproduced -0.8% cross-session),
  MAXDIFF-VS-DEQUANT 1.504533 = L2 verbatim, ROW0-PARITY-MAXDIFF
  0.000488 = the pre-existing d89 rows-vs-per-row state; M=1 parity
  ref 54.9 us.
- FACE-B (full HBM contention, a concurrent 2GiB streamer): 443.8 us
  = 2.78x the isolated — the base kernel IS contention-sensitive (the
  streaming design's target, directly demonstrated); P2 window
  3264-3319 MHz (sustained face).
- FACE-C (in-context, the L1b OFFICIAL invocation verbatim, d89):
  42.18 / 42.19 / 42.27 t/s = the banked 42.41-42.45 class (60.0-
  60.2% of the 70.21 anchor), TPK 3.625, D1/D2/D3 96.9/86.3/98.1; P2
  window median 2674 MHz min 54 max 3227 (the bursty-DPM ramp class;
  the e2e reference clock state = the 2385-median sustained face per
  the L1b card, NOT the bursty ~2.6).
- K2 RULING (pre-registered): CLEARED — the in-context gap vs the
  isolated face (+48%, 76.7 us) is partial-contention + sync(13.3 us)
  + DPM class, far below the 284.4 us full-contention degradation —
  the stalls ARE HBM-stream class, the design case stands, the build
  is green-lit.
- BASE efficiency (the FMA-ROOFLINE yardstick, clock-normalized,
  machine-capacity-anchored): 356.5e6 FMA / 159.4 us = 2237 GFMA/s
  achieved = 77.0% of the sustained 2905.7 GFMA/s machine capacity;
  at the 2.616 GHz sampled P2 window = 83.5% — the WAVE-21 82.2-
  84.2% band reproduces.

NOT RECOVERED at salvage — the sustained-clock isolated baseline P2
window (Face A ran as the 2s burst right after idle; the in-run
window uncaptured) -> re-run in leg 1 (DONE, §5). NOT RECOVERED —
Phase 2 (the build + the A/B): died at a root-caused one-line fix
(the vendor CMakeLists.txt is an UNTRACKED local file in the lane
tree, a byte-identical copy of the tracked CMakeLists.upstream.txt;
the clean 2add222 worktree carries only the .upstream copy) -> fixed
in leg 2.

## 4. Phase 0 (banked from t3673)

The mechanism read + the design spec + the P1 off-box sources are
RECOVERED and banked in §3. The design, as realized in commit
aab450b: (a) the per-column 16B weight tile is loaded ONCE per (c,
k-tile) and shared across all M rows (the base re-loads it once per
m: 4x -> 1x); (b) the NEXT k-tile's c-tiles are software-pipelined
into a register double buffer (the mr3_pref x-tile idiom transposed
to the weight stream — while the current k-tile's decode + FMA runs,
the next k-tile's HBM loads are in flight). FMA count + per-row order
INVARIANT (the row-exact contract): verified source-line by source-
line in this leg — the per-(m,c) la chain is the SAME q-major/j-
minor 32-FMA over the SAME decoded values (the same ws[4] inline
shift+mask+cvt chain, the t1281 codegen-safe form; the tile bytes are
bit-identical: same address, same 16B, only the load time and the m-
deduplication differ), same s/b scalar loads, same x-tile load + lx
chain (base verbatim, the F3-M4X has_bias-only lx audit preserved),
same `acc[m][c] += s*la + b*lx` update, same 5-stage __shfl_down
reduction, same T cast. The in-build check (G2): the MAXDIFF/ROW0
parity values are bit-identical across all arms = the d89 values.
Grid/block unchanged (the 6-wave 24-col block of record; the stream
arm forces rw=6 so the block split stays off in this arm). Register
cost: base ~100 VGPRs + the double buffer 2 x BN x 16B = 32 VGPRs
~= 132 — the 1-wave/slot occupancy drop vs the base 2-wave/slot band
was the named codegen risk (128 VGPR/wavefront is the slot line);
the wall result (−6.3%) says the occupancy cost did not eat the
overlap win. Dispatch (qmm.hip): the use_stream static (env
MLX_ROCM_QMV_ROWS_STREAM, DEFAULT OFF), the LAUNCH_QMV_ROWS_MSG_S
macro + the use_stream-first branch in LAUNCH_QMV_ROWS_MSG_GS, the
#undef after the use site. Ride-along doc fixes (WAVE-21 F4,
comment-only, same commit class, G1 binds): the kernel header
register-estimate line (wn[8] -> the t1281 ws form + v4[8], ~= 104
VGPRs), the kernel header stale "DEFAULT OFF" dispatch line, the
qmm.hip t1253 extension comment stale "DEFAULT OFF" line — all
DEFAULT ON since W1-FIX.

## 5. Phase 1 faces (banked; leg-1 re-run DONE)

Banked as measured in §3 (the census log + the Phase-1 TERMINAL say).
Leg-1 re-run — the sustained-clock isolated M=4 baseline (d89 wheel,
NO build, ONE lock hold per run, GPU[0]; the P2 window captured in-
run):
- Run 2 (8 back-to-back L2 vehicle runs): 159.1-159.6 us across R1-R8
  (warm R5-R8 = 159.2/159.2/159.2/159.4); the P2 samples report DPM
  level 1 (0.5-1.2 GHz) — the sysfs DPM state lag class.
- Run 3 (ONE process, a continuous 120 x 500-op loop — this leg's
  own vehicle microbench-sustained.py (md5
  b52b28108ea2ab7154b8fd9d278e9e56, ledgered in the run log; the op
  call + seed-0 tensors verbatim from the L2 microbench.py, md5
  4ec543f344474a38e9b9d31c99822329)): **159.9 us (349.5 GB/s), the
  median of the middle rounds R30-R120; 159.6 us all-rounds median;
  the per-round wall stable across the whole 12 s continuous load
  (round 120 = 160.4 us)**; the P2 window shows DPM committing to
  **sclk 2913-2926 MHz (level 1) held across the continuous window**
  — the sustained state for this mixed FMA+HBM workload (the pure-
  FMA capacity probe commits 3.28-3.30 GHz; this shape does not).
- RULING: the isolated face is **clock-class-invariant (159.1-159.9
  us, ±0.4%, across the 2.6-3.3 GHz class)** — the L2 burst face,
  the census FACE-A, and the run-3 sustained face are the same
  number; the reported DPM state lags the actual boost (an FMA-bound
  kernel cannot hold 159 us at a reported 0.5-1.2 GHz). The Phase-1
  (a) requirement is met by the run-3 committed window 2.91-2.93
  GHz.
- EFFICIENCY AT THE COMMITTED WINDOW (2.92 GHz): 356.5e6 FMA / 159.9
  us = 2229.5 GFMA/s achieved = 86.3% of the clock-scaled measured
  machine capacity (2583 GFMA/s, the 2905.7 @ 3282 MHz anchor
  scaled) = 74.5% of the theoretical roof (2990 GFMA/s; roof 119.2
  us).
- Placement probe (run 3): LEG-G0 only (VRAM 7% mid-hold -> 0% post-
  free), ALLOC-OK/FREE-OK. MD5 ledger d89fe540 / 10c1b831 invariant
  PRE/POST both run 2 and run 3; lock trap-released.

## 6. Phase 2 (ONE build + the A/B)

THE BUILD (container mlx72l3, the proven mlx72 env mirrored; flags =
the proven bld0 invocation verbatim: cmake -S vendor/mlx-rocm-
upstream -B build/a0ctl -DCMAKE_PREFIX_PATH=/opt/rocm -DMLX_BUILD_ROCM=ON
-DCMAKE_HIP_ARCHITECTURES=gfx1201 -DBLA_VENDOR=OpenBLAS -DBUILD_SHARED_LIBS=ON
-DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF
-DMLX_BUILD_PYTHON_BINDINGS=OFF, make mlx): 10 attempts, 8 root-
caused env gaps (all env-class, none design-class): (1) the t3673
death cause — the untracked vendor CMakeLists.txt (the .upstream copy
cp'd, byte-identical verified); (2) cmake missing in the fresh
container (apt 3.28.3, the proven version); (3) the BLAS dev set
(libopenblas-dev + liblapack3/liblapack-dev — the unversioned
libopenblas.so the FindBLAS check needs); (4) git missing (the
gguflib/fmt/json FetchContent clones); (5) the 8 ROCm apt packages
the proven container carries (rocblas hipblaslt hipblas-common
hiprand rocprim rocroller rocthrust rocwmma — the /opt/rocm/lib/cmake
set mirrored by package list); (6) the untracked lane-local mlx.pc.in
(255 B, the lane copy cp'd); (7) the flag-name typo in the t3673
build runner (-DBUILD_TESTS=OFF -> -DMLX_BUILD_TESTS=OFF, the option
default ON = add_subdirectory(tests) on a missing dir); (8) the
baked-in shim: the vendor build rule (mlx/backend/rocm/CMakeLists.
txt:250, tracked at 2add222) force-includes /tmp/hipblas-shim/
cccl_shim.h + -I/tmp/hipblas-shim and the CCCL tree resolves from the
hand-installed /usr/local/include (thrust/rocprim/hip/hipblas +
cccl_shim.h) of the proven container — both mirrored byte-identical
(the shim cccl_shim.h md5 38b5bf51bbe8bc3838ad9c2bb6c417b0 in the
host /tmp and the proven container; a build-only macro prelude, no
kernel semantics change; + /usr/include/lapack.h + the 4 lapacke
headers, the proven container's set, the 24.04 apt packages no
longer ship them there). Build #10 (04:04Z -> 04:18:43Z): CMAKE_RC=0,
**[100%] Built target mlx, MAKE_RC=0, zero compile errors** (the
mmq.cuh:1087 loop-unroll warning = the known benign class). libmlx-
new = **0c3d4eef7f71e01f16ad21db2fe2760e** (235,107,616 B; the d89
lib = 224,955,584 B; the delta = the stream kernel instantiations +
the 2add222 tree state). Symbol gate: qmv_rows_msg_stream_kernel 36
+ qmv_rows_msg_kernel 72 dynamic symbols present. Repack: the d89
wheel (stepA-forensics-tmp/wheel.whl, md5 4e1249696e94a81057485f52d85e71bf,
contents = the d89fe540/10c1b831 pair verified, t3317dev3 dist-info)
unpacked to stage-new + libmlx.so swapped (python-zipfile, the box
has no unzip — a named harness delta); stage ledger PRE/POST
invariant (0c3d4eef + 10c1b831); core import under the census ENV
verified (the stage lib loads, the device bind is the census class).
The l3-tree box branch = aab450b + 592c6b5 (the ride-along doc fixes)
+ 77e11ce (the tld.cpp scratch drop) — the built lib == this branch
tree.

THE A/B (same session, GPU[0], the lock per section):
- G1 (new wheel, STREAM=1, the L1b OFFICIAL invocation verbatim,
  prewarm + 3 rounds): **FAIL — prewarm S0 memory fault** (attempt 1
  04:28:10Z, fault at [t4r] l=6, 49,603 trace lines, hung post-fault;
  the mechanical re-fire 04:41Z, fault at [t4r] l=7, 47,441 lines,
  same class).
- G1N (new wheel, NO stream env = the tree-equivalence arm + the G3
  arm C result): **FAIL — same prewarm S0 fault** (1/1, 47,541 lines)
  — the fault is wheel-wide, not stream-specific; the streaming
  kernel is exonerated.
- G2 (per-shape isolated, the L2 microbench verbatim, new wheel):
  **DELIVERED** — arm A 161.2 us (312.2 GB/s), arm S 151.1 us
  (332.9 GB/s) = −6.3%, arm H 166.6 us (302.0 GB/s) = +3.4% (the L2
  flat verdict reproduces), M1 55.9 us (897.9 GB/s); MAXDIFF-VS-
  DEQUANT 1.504533 + ROW0-PARITY 0.000488 bit-identical all arms; P2
  windows in-run (all four arms in the same ~8 s continuous window =
  same clock class; the reported DPM level-1 lag class, the leg-1
  committed-window citation applies).
- G3 (e2e A/B): NOT RUN for the new wheel = G1/G1N are the arm S/C
  results (the same verbatim invocations, both prewarm-faulted).
- INSTR (the L1b t3316 per-op vehicle, the 236.1 us in-context wall):
  NOT RUN for the new wheel (the shared faulting prewarm phase; the
  vehicle md5-ledgered: l1b_wrap.py a9afbcda022338f47024a5297a7ab259
  + t3316prof.py 85e06ea83e9ad1751fbce3b6a6e9c08c; the target row =
  gemm_shape["verify|4|5120|17408"] = the 3869.05/16384 = 236.1 us
  banked face).
- d89 control (the census FACE-C invocation verbatim, d89 venv,
  04:38:08Z): rc=0, 42.16 t/s, 0 faults, 0 trace lines, alltoks
  e5e5802d/272fc82b — the box state is GOOD post pool-switch.

## 7. What is owed (the K4 face)

The e2e claim of the streaming fix (the G3 t/s vs the 70.21 anchor +
the INSTR in-context wall vs 180 us, the K1 inputs) is blocked by
the S0 prewarm fault class of the 2add222-based rebuild — the A2/B3
artifact-anchor forensics (the 11-21 named state does not byte-
reproduce from the 2add222 git tree; the owner axis = the kqfg-
definition/LD_PRELOAD class per the A2 terminal). Owed, in priority:
(1) a d89-equivalent rebuild carrying the A2-named state (the kqfg
A/B definition kquant_file_gemm.hip := ed585d1d + the W3.1.1 mmq.hip
:= 3883b4f5 + the 11-21 toolchain state) so G1 can pass, then the G3
+ INSTR faces on the stream arm (the fix code is banked in this
branch — a drop-in onto a G1-passing build); or (2) the S0 root-
cause on the stage4k mul_mat_q path (fresh-VA class) — the
forensics-owned leg. NO second build on the streaming design in this
leg (the K1 tail binds); the next named e2e candidate after a
G1-passing wheel is launch-batching (613 ops/step, +2-4% class) if
the streaming e2e face lands >180 us OR t/s <45.

## 8. Contract accounting

- Wall: salvage ~40 min; leg 1 ~35 min; leg 2 (build fights + build
  #10 + A/B) ~2h; card ~1h. Total ~4h effective (the t3673 3h07m +
  this leg; the ONE build slot was spent, MAKE_RC=0).
- G1: FAIL (new wheel, both arms; the d89 canary of record PASS —
  the banked census 3/3 + the same-box control 272fc82b). G2:
  DELIVERED (the fix number, §1). G3: not claimable (G1 break). K1:
  not evaluated on its face. K2: cleared. K3: fired. K4: fired co-
  terminally.
- No push to main (branch only, §9). The d89 venv untouched on exit
  (md5-ledgered PRE/POST/EXIT); locks released; /tmp clean on host +
  containers; serve lane gone to hydrogen (recorded); GPU[1] band
  untouched (0% throughout).

## 9. Check lines

- Branch `t34XX-decode-gap-l3-rowsmsg-streaming` from main 3e84320e;
  card committed on the branch PER LEG GROUP (f09bb27 leg-0 salvage
  + fix code / a1e66e2 leg-1 sustained face + build fights / this
  terminal) — the T22 countermeasure held: the mechanical death did
  not orphan the work (the salvage recovered all of Phase 0/1 from
  transcript + box residue in <1h).
- The fix code in this branch = on-box l3-tree aab450b + 592c6b5 +
  77e11ce (the built lib 0c3d4eef == this tree).
- persona 0, wrap 0 (flowing, one paragraph per line), format clean.
