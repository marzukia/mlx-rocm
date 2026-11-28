# S5-2 run 5b step 1: the pre-leg gates + the exact-fix read + the fix diff

RUN 5b of s5-2 (the per-op sync-wait fix leg), continuing the leg wall-killed mid mechanism-read. State of record: the step-0 box-state ledger + the step-1
mechanism read + the step-2 58x census (both arms, 16 steps each, matched-clock
legs).

## 1. The box state (gate (a)) + the B3 residual, re-adjudicated

- guest-a is UP on the physical host (`andryo@100.78.68.72`; the old-VM path
  `192.168.122.234` via the dead old-neon proxy is obsolete — the docs'
  `/home/guest` paths = `/home/andryo` in reality). GPU lock free, kfd free,
  no orphan procs, before any leg.
- The amdpkgs 10.1 userland (`/opt/rocm/core-10.1`) is **GONE**; the system
  ROCm userland (7.15-era, `/opt/rocm`, ROCm 6.4.3 tag on amdgcn-amdhsa) is
  what the working wheels link. The B3/r5probe build (14:20Z, 11-28) used the
  stale `CMAKE_PREFIX_PATH=/opt/rocm-7.2.0` → its wheel is a 7.2.0-era build.
- **B3 re-adjudication (new data, 18:29Z):** the B3 wheel (the
  wheelout-r5probe whl, the same file as the B3 log's sha256 e3ba4145)
  **IMPORTS OK** (`import mlx.core as mx` → `B3 IMPORT OK
  0.32.3.dev20261128+b9cb137`, RC=0) in a clean venv (a copy of the venv-ar
  base, the B3 wheel unpacked into site-packages). The B3 import failure
  (16:51Z, `undefined symbol: hsa_amd_external_semaphore_handle_close, version
  HSA-amd-hsail-runtime`) was a **venv-specific failure** (the venv-r5probe
  environment), not a wheel property: the wheel carries no RPATH to the 7.2.0
  prefix, and the system `libamdhip64.so.7` exports the hsa_amd_external_
  semaphore symbols. The B3 A/B **verdict is still NOT RUN** (the B3 leg is a
  tooling failure: the venv create + the pip step both failed; rc2=127).
- Working tree restored to the state of record: `git checkout -- .` + the WIP
  diff of record re-applied (scripts/s52r5-wip-diff.patch, 11 files), HEAD
  b9cb137, allocator.cpp md5 35d32ec63dd9643f06c5b819fa70f7cd (matches step 0),
  the `g_release_shadow` default line intact (`return e != nullptr && e[0] ==
  '1';` = default OFF = the venv-ar control semantics).
- **Decode-start smoke: PASS.** venv-ar control, c7run-r4, `--maxtok 16`,
  flock-held, 18:30Z: RC=0, n_out=16, decode start clean (no the WIP-crash
  class), prefill 200.6 s, 16 steps at 1.56–1.92 s/step (the stock class),
  clean exit, box clean post-leg (kfd free; the one pgrep hit = the self-match
  of the check command). The 16-token leg md5 3848086972… is the 16-token
  prefix class (the 64-token control = 387b252b; different token counts,
  different hashes — not a mismatch).

## 2. The mechanism, finalized from source (gate 1): the sub-mechanism, closed

The open sub-mechanism from the killed leg: **does the shadow env gate the
sync itself?** — **NO.** Read from the WIP tree of record:

- The per-op wait is the `G1_HL_SYNC("hipDeviceSynchronize (raw_ptr)", …)` call
  in `Buffer::raw_ptr()` (allocator.cpp, the non-capture branch): an
  **unconditional** device-wide sync on every host read. `G1_HL_SYNC` is a
  pure logging macro (g1_hiplog.h:29) — it never skips the sync.
- `g_release_shadow` is checked in exactly two places: `flush_host_shadow`
  (the non-capture H2D path) and `flush_all_dirty_shadows` (the capture path,
  via the T3435 deferred `shadow_release_pending` re-free at the next non-
  capture raw_ptr). Both gate the **shadow's lifecycle** (the
  `hipFreeHost(buf->host_shadow)` release after the H2D completion), not the
  sync.

So the env does not remove the wait — it changes the pinned-shadow lifecycle,
which changes the KFD completion-event retirement on the runtime-internal delivery stream that the (unconditional) sync waits on. The census's verdict holds and is now mechanism-complete: **the per-op wait is a KFD completion-
event retirement latency on the runtime delivery stream (the single tracked stream 0x3e54a6b0, pending on both arms — 32,640 vs 26,304 slow syncs/leg), and the stock vs shadow difference is a wait-semantics difference, not a pending-work difference.** Stock: the pinned shadow stays allocated for the buffer lifetime → the async-copy completion event is not promptly retired
(the gfx1201 property) → every per-op hipDeviceSynchronize waits ~952 µs.
RELEASE: the hipFreeHost after the H2D completion forces the driver to retire
the event → the next sync returns in ~16 µs. (27,045 fresh hipHostMallocs/
leg = the shadow re-allocation churn under release; the 408 blocking 8 KB
D2H reads/step = the per-op read path.)

## 3. The exact fix (the named candidate, the existing path, no new kernel)

Named candidate: **the release-on-completion path (T3434/T3435), default-on** —
i.e. "async delivery with no per-op completion dependency" from the gate-1
menu. The fix touches the existing delivery path only (the flush paths + the
env default); no new kernel family, no new read path, no device-resident
weights.

The fix diff (scripts/s52r5b-fix-diff.patch, allocator.cpp only, 3 hunks):

1. `g_release_shadow`: **default ON** (the release-on-completion path is the
   default; `MLX_ROCM_RELEASE_SHADOW=0` selects the stock legacy hold-shadow
   behavior, `=1` is explicit on — the env still wins when set). Comment
   updated with the mechanism (the KFD event retirement, the 952 vs 16 µs).
2. The R5 probe hunk 1: the `g_r5probe` static block — **removed** (the WIP
   diff's own note: "temporary; reverted before the run-5 gate build").
3. The R5 probe hunk 2 (the `[R5F]` in flush_all_dirty_shadows) + hunk 3 (the
   `[R5P]` in raw_ptr) — **removed**.

Correctness posture: the release-on-completion path is the **exact code path
the census shadow arm ran on this vehicle** (17:33Z leg, 298.4 s span, the
md5 387b252b bit-identical, no crash) — the default flip only changes which
default a fresh process takes, not the path. The control arm (the venv-ar
library, the env unset) keeps the stock semantics exactly.

Gate-4 check: the fix removes the per-op wait **without breaking semantics**
(the shadow arm proves it, bit-identical md5 on this vehicle) — gate 4 does
**not** fire; the OP-stance default-flip item [the t3621 config lever] is
subsumed: the default flip IS the mechanism-backed presentation of that lever, and the A/B below measures it.

## 4. The gate-2 build + the gate-3 A/B (see the step-2 doc for the ledger)

Build recipe (the venv-ar recipe — the proven one): a fresh venv (a copy of
the venv-ar base: the system python 3.14.8; note the system `python3.14 -m
venv` create fails now — ensurepip missing, the python3.14-venv package is
gone; both working venvs are uv-style / manual-install, neither has a pip
module — wheel install = unpack into site-packages), then
`pip wheel . --no-deps --no-cache-dir` with `CMAKE_PREFIX_PATH=/opt/rocm`,
`CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201
-DBLA_VENDOR=OpenBLAS"`, `touch` of the edited TU, `pip cache purge` after.
Gate-2 check: the new library md5 ≠ cdb74a5794fed2bdfec5103e085969c6 (the
build cache gate) + import OK in the fresh venv.

A/B (the step-2 doc): the fix venv (the default on, the env unset) vs the
venv-ar control (the env unset), matched-clock legs (15 s --showclocks +
--showperf cadence, the 100-step warmup, no SDK preload, DETACHED + flock-held
sessions, samval-first, ORDER-SWAPPABLE, the box clean pre / inter-leg /
post), M64 + M128. GATE: the per-step sync class drops to the shadow class
(17.1 ms p50 face) AND the M64 wall improves ≥1.5x vs the control AND the md5
= 387b252b bit-identical at M64 (the token path untouched; if it moves = the
A2a near-tie check class).
