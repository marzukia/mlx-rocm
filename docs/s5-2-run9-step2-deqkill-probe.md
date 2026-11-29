# S5-2 RUN 9 - step 2: dequant-ALU probe A/B + the discrimination verdict (scope i)

Box: neon (`andryo@100.78.68.72`, dGPU gfx1201, ROCm 10.1). Legs run under one
flock holder on `/home/andryo/gpu.lock`; 15 s clock sampler (SYSFS face EBUSY
on this box; the `rocm-smi` busy face carries the state: **dcefclk 219 MHz,
busy 100%** in-run - matching the banked run-6 state sclk ~3300 / mclk 772 /
dcef 219).

## 1. Gate 0 - WIP-SMOKE (the vehicle, before GPU investment): PASS

`SMOKE-R9` (venv-r7 lib `bfbb8b01`, the clean-exit variant `c7leak-r7.py`,
16 tokens, env unset = the default-on release path, `HIP_VISIBLE_DEVICES=0
HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1`):
- **RC=0**; decode start clean: `out_tokens=16`, `decode_wall=25.37s`.
- `MS-STEP p50 = 1576.42 ms` (the ~1579 banked vehicle class).
- `MD5 first100 = 3848086972ea274e66d4efaef7d7431d` - the banked 16-token
  vehicle record, exact.
- `[cfgq2k] M=1 N=10240 K=5120 fallback=1 J_best=16 cfg.I=64 nthreads=128
  nbytes=28224 ntx=1 nty=320` - the active path is the file-vecdot config
  (the step-1 section 1/3 of record).
- Clean exit: `[leakfix] exit: destroyed 16 tracked run-515 no-destroy
  streams` (the run-7 leak fix; the 1384/2520 leak class stays closed).
- Box clean pre/post (kfd free, VRAM back to the full 17095983104 B).

Gate 1 - probe build: PASS. Probe tree = `cp -a` of the as-run tree (the
venv-r7 build state; the stale CMake cache removed from the copy) + the
`S52R9-DEQKILL` patch (applied clean, 2 markers; the patched
`mmq-vec-dot.cuh` md5 `d79614b8…` vs the as-run `2009af93…`). Wheel = the
run-7 recipe (fresh build dir, `/opt/rocm`, gfx1201), `BUILD-RC=0`. Probe
venv = venv-r7 base + probe wheel. **Probe lib md5 `6969f66896f743c6bf3b38ba4f1f4095`
!= vehicle `bfbb8b01…` + import OK** (the build-cache gate of record).

## 2. Gate 2 - the A/B (16 tokens, matched clock, same harness/env)

| arm | venv / lib | patch | MS-STEP p50 | tok/s | MD5 first100 |
|---|---|---|---|---|---|
| A (vehicle) | venv-r7 / `bfbb8b01` | as-run | **1580.77 ms** | 0.6296 | `3848086972ea274e66d4efaef7d7431d` |
| B (probe) | venv-r9probe / `6969f668` | + S52R9-DEQKILL | **1230.82 ms** | 0.8242 | `0f8d32c6d7c00fb6b2c78f936e4d5d78` |

- Delta: **349.95 ms/step = 22.1% of the vehicle step** (tok/s +30.9%).
- Arm A's md5 is exact to the banked 16-token record (the vehicle is the
  vehicle); arm B's tokens diverge by design (the probe arm is a timing arm -
  tokens not gated).
- Both arms: `[cfgq2k] J_best=16 cfg.I=64 nthreads=128` (the file-vecdot path
  active in both), the in-run clock state identical (dcef 219 MHz, busy 100%,
  15 s cadence).
- The probe removes the per-element dequant chain: the 2-bit code extract
  (shift + AND, ~3 ops), the `(q*(sc&15))*d` mul chain (~2 ops), the `- c2`
  sub (1 op), the `c2 = (sc>>4)*dmin` term (1 mul, per-k). Kept: the weight
  loads (dd 4B + sc 1B + b4a/b4b 4B - the gather), the y side, the 8-FMA
  core, the xquant kernel, the per-call malloc. The removed fraction is ~60%
  of the per-element dequant ALU (5-6 of 9-10 ops; the per-k `c2`/`mn` work
  is partially kept via the `dmin` stub).

## 3. The numbers (labeled: measured vs derived)

- **Measured:** partial dequant removal = **22.1% of the step wall**
  (349.95 ms of the 1580.77 ms vehicle step).
- **Derived (proportional, labeled):** extrapolating to a full dequant removal
  at the ~60% removed fraction: the full dequant-ALU share is
  **~34-37% of the step wall** (~540-580 ms). Not linear (the ALU pipeline
  is partially hidden by the load stalls), so read it as: the dequant ALU is
  **a quarter to a third of the wall, and the measured lower bound is 22.1%**.
- **Measured:** the dequant-ALU-free step is still **1230.82 ms** - the
  gather + FMA core + y side + xquant + non-GEMM ops. The KQLinear GEMM
  buckets (the run-3/6 banked walls: GEMM_OTHER 980.7 + GDN 609.8 + ATTN
  139.7 + LMHEAD 43.4 ms/step = 1773.6 ms/step measured per bucket, vs the
  1580.8 ms step class - the cross-run class difference) remain the dominant
  term in the probe arm.
- **Derived (proportional bucket attribution, labeled):** the 350 ms dequant
  delta spreads over the 408 KQLinear GEMM calls (~0.86 ms/call); the
  GEMM_OTHER bucket's share is ~350 x 195/408 ~ 167 ms ~ **~17% of the
  980.7 ms GEMM_OTHER wall** (proportional, not per-bucket measured).
- The effective read bandwidth of the GEMM (the banked 5.82 GB/s in
  GEMM_OTHER) is unchanged in kind in the probe arm: the loads are kept, so
  the residual wall is still the load-latency structure (step-1 sections 2-3).

## 4. The discrimination verdict

**Guardrail 1 (a named fixable cause) - established. Guardrail 2 (a
format/structure-class limit) - NOT established.**

1. **Named fixable cause #1 - the dequant ALU chain of the Q2_K file-vecdot**
   (measured 22.1% of the step wall for the ~60% removal; ~34-37% full-
   removal extrapolation): the per-element 2-bit code extract + the
   `(q*(sc&15))*d - (mn)*dmin` chain at 2 waves/CU is a large, named,
   in-family fixable term. The fix shape (a future run, not this one):
   restructure the dequant - pre-dequant the 16 code bytes of a block window
   into 16 values with a wider extraction (the code is 1 byte per element, 2
   bits each; the extract is byte-granular ALU that can be vectorized across
   the 16-element window), or dequant from an LDS-staged copy at wider
   granularity.
2. **Named fixable cause #2 - the serial, non-prefetched 4B/1B weight load
   structure at 2 waves/CU** (step-1 section 2: no 16B vectorization, no
   cross-iteration prefetch, 4 CTA barriers + 2 global->LDS loads per 256-K,
   per-call xquant kernel + per-call malloc): the dequant-ALU-free kernel
   still runs at 1230.82 ms/step with the GEMM dominant - the load-latency
   structure (step-1 section 3: ~256 threads x a few loads in flight vs the
   ~22 KB/CU needed to hide the round trip at the 359 GB/s floor) is the
   dominant residual. The fix shape (a future run, not this one): LDS-stage
   the 1344B contiguous 16-block window with 16B-vectorized double-buffered
   loads across kb0 - the pattern the in-tree `kqfg_mr_gemm_kernel` already
   implements for the 64-row path - plus higher occupancy.
3. **Why the format class is not the limit:** the Q2_K format streams
   contiguously (84B blocks, K-major, read exactly once per CTA-k - step-1
   section 2.1); the 2-bit extraction is ALU, not a memory-access-pattern
   defect; the banked T3388 dp4a port (1.42 GB/s, 6 waves/CU, serial K-loop
   latency-bound) is the same wall shape, i.e. the wall is the kernel access
   structure, not the format. A properly structured kernel (16B-vectorized
   LDS staging, double-buffered, higher occupancy) can stream the blocks at
   near-HBM speed - the 359 GB/s READ floor is reachable for this format.

**One-line verdict:** the 61.7x GEMM_OTHER gap is a **fixable kernel
structure** (the file-vecdot's dequant ALU chain - measured 22.1% of the step
wall - plus the serial non-prefetched 4B/1B load structure at 2 waves/CU -
the dominant residual), **not** a Q2_K format/structure-class limit.

## 5. What this run does NOT do (scope boundary)

No fix is attempted (the task is measure, not fix). No per-bucket measured
efficiency (the bucket attribution is proportional, labeled). No rocprofv3
(broken on the box - the fleet-memory finding of record). The 16-token A/B is
the dequant-ALU share of the step wall; the per-bucket split (GEMM_OTHER vs
GDN vs ATTN vs LMHEAD) is the proportional derivation of section 3.
