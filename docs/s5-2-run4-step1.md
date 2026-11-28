# S5-2 run 4 — step 1: the stock-arm host counter session (sessions, counters, verification)

One flock-held GPU session on guest-a (RX 9070 XT, gfx1201, ROCm 10.1 guest userland), back-to-back legs, 15 s clock cadence, session window 12:24:19Z → 12:55:53Z (31.6 min).
No SDK preload on any leg (run-3 finding: the rocprofiler-SDK preload changes the token
stream on the C1 wheel). No wheel build; the host cost is measured by a pure-logging
`LD_PRELOAD` interposer plus the c7run-r4 per-step boundary markers.

## Vehicle (re-verified at session start, the PROV block)

- venv-ar lib md5 `cdb74a5794fed2bdfec5103e085969c6`, wheel
  `mlx-0.32.3.dev20261127+b9cb137` (the C1 control wheel; the b9cb137 build tree is
  local-only and deleted, so the flush-path source is not inspectable — the behavior is
  read from the API surface instead).
- model sha256 `3b8d3c60…`, prompt 28574 B / sha256 `be02c4f1…`.
- env on every leg: `MLX_KQFILE_MMQ_M1=1`, `HIP_VISIBLE_DEVICES=0`,
  `HCC_AMDGPU_TARGET=gfx1201`; leg L3 adds `MLX_ROCM_RELEASE_SHADOW=1`.
- shim md5 `2e6daf76ea7bbb7d5a5ecc0ad6c8b22` (the dlopen-fallback resolve, the
  hip-enum kind table, the blocking-copy nesting guard), c7run-r4 md5
  `ad9604b062e648f4a0d1fc095a76cac7`, c7run-orig md5 `3c70a78a027fcc1892c2837c1853055b`.

## Counter surface

- The interposer logs 7 entry points, one line per call
  (`ts_ns|name|kind|nbytes|rc|dur_ns|stream|nested`): `hipMemcpy`, `hipMemcpyAsync`,
  `hipStreamSynchronize`, `hipDeviceSynchronize`, `hipStreamCreate`, `hipHostMalloc`,
  `hipStreamDestroy`. It is pure-logging (it returns the real call's result; the only
  runtime dependency is the dlopen-fallback symbol resolve, verified neutral below).
- c7run-r4 writes a per-step boundary line `idx it0_ns s0_ns e_ns` (`s0` before
  `model()`, `e` after `mx.eval`), plus a `DECODE-START` line. The attributor slices the
  host log into step windows `[s0, e]` and the inter-step gap `(e_prev, s0_cur]`.
- Per-step classes (ms/step, p50 unless noted): the H2D/flush class = the chunked-async
  host-staging copies (kind H2D, plus chunked-async D2D — the run-dependent `is_managed`
  state of the buffer, same code path; see the 2 GiB sanity below); the sync class =
  in-step `hipStreamSynchronize` + `hipDeviceSynchronize` durations, with the
  sync-after-same-stream-async portion attributed to the transfer; the gap class = the
  inter-step window with its own D2H / H2D / sync subtotals; everything else (the GPU
  execution, the launch/host time that does not pass the 7 entry points) = the remainder.

## Verification (in-session, before the legs)

- **Sampler validation**: the 2 GiB hold delta 2 357 833 728 B > the 1.5 GB threshold —
  the device memory is real and the box is the vehicle.
- **Shim sanity (2 GiB hold under the shim)**: 132 distinct events per single run —
  2 host-mallocs, 21 chunked-async host-staging copies per direction (the 100 MB + 48 MB
  chunk pattern, per fresh stream), 42 stream creates, 42 stream syncs, all rc=0. The
  flush kind is run-dependent (H2D in one session, D2D in another; the `is_managed`
  state of the 2 GiB buffer) — the attributor counts both as the flush class.
- **Neutrality control**: CAL-A (M2, no shim) vs CAL-B (M2, shim) produce
  bit-identical token streams (md5 first100 + full, both `ca803647…`) — NEUTRALITY-PASS.
  The shim changes nothing observable in the token stream.
- **Depth-scaled timeouts** per the S4(2) first-fire lesson (L1 2700 s, L2 4500 s,
  L3 2700 s).

## Legs (steady convention: M64 = all 64 steps; M128 = p50-all (128) + steady ≥100 (n=28))

| leg | env | rc | md5 gate | ms/step p50 | reference |
|---|---|---|---|---|---|
| CAL-A | M2, no shim | 0 | — (control) | 1640.2 | t3621 1641.9 |
| CAL-B | M2, shim | 0 | — (control) | 1651.0 | CAL-A 1640.2 (bit-identical stream) |
| L1 | M64 stock | 0 | PASS `387b252b` | 2695.7 | recorded 2713.3 |
| L2 | M128 stock | 0 | FAIL `6b3a4162` (want `23558e8f`) | 4080.9 all-128; 6670.0 steady ≥100 | recorded 4084.6 (p50-all) |
| L3 | M64 shadow | 139 (the known tail segfault, t3621, reproduced 3×; the md5 line is printed pre-crash) | PASS `387b252b` | 1579.1 | t3621 1584.4 |

The L2 md5 gate fails and the L2 wall does not: the L2 stats carry 15 narrow-margin
steps (margin < 0.1 — argmax near-ties; L1 carries 0), the known bit-nondeterminism
class at depth, while the p50-all wall reproduces the record within 0.09%
(4080.9 vs 4084.6). Gate (a) is an in-session comparison (L1 vs L2, same card state),
so it is not affected by the stream divergence. The L3 rc=139 is the known stock-wheel
tail segfault (reproduced 2× in t3621, 3× counting this session); the md5 line is
printed before the crash, which is what the gate reads.

## Clock / memory context

- 15 s cadence clock trace per leg: L1 sclk n=130, range 0–3355 MHz, in-decode
  181–3324 MHz; L2 n=250, 0–3329, in-decode 96–3184; L3 n=100, 0–3353, in-decode
  219–3352. The GPU spends decode time at sub-200 MHz floors — the step wall is a
  mixed host-wait + GPU-at-low-clock story, not a sustained-max-clock story.
- Per-leg host log volume: L1 165 995 lines, L2 311 340 lines, L3 166 011 lines;
  the per-leg sync census: `hipDeviceSynchronize` 84 784 (L1, L3) / 151 600 (L2)
  whole-leg, 1 043 per step (median, in-step window) / 1 077 (max) in all three legs —
  the sync call count is depth-independent and shadow-independent.
- VRAM: baseline 59 916 288 B, post-LEG-CAL-A 62 070 784 B (the model resident; the 2 GiB
  sampler validation is released before the legs).

Data of record: the per-leg `.bnd` + `.host` files (session window, single flock-held
session, back-to-back), the `s52r4-session.log` (the PROV / gate / MS-STEP lines), the
clock traces. The analysis is step 2.
