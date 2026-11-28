# S5-2 run 5b step 2 — the gate-2 build ledger + the gate-3 A/B validation

## 1. The gate-2 build (the one build into a new venv)

- Fix diff (scripts/s52r5b-fix-diff.patch, allocator.cpp only, 3 hunks):
  `g_release_shadow` **default ON** (the T3434 release-on-completion path is
  the default; `MLX_ROCM_RELEASE_SHADOW=0` = stock legacy, `=1` = explicit on)
  + the R5 probe hunk removed (the WIP diff's own note: "reverted before the
  run-5 gate build").
- Tree of record restored on the box (b9cb137 + the WIP diff of record,
  allocator md5 35d32ec6), the fix diff applied (patch rc=0, probe lines 0,
  the default-flip line present), `touch` of the edited TU, then
  `CMAKE_PREFIX_PATH=/opt/rocm CMAKE_ARGS="-DMLX_BUILD_ROCM=ON
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DBLA_VENDOR=OpenBLAS"
  gauntlet-build-venv/bin/pip wheel . --no-deps --no-cache-dir` (the system
  prefix — the amdpkgs 10.1 userland is GONE; the B3/r5probe build's
  `CMAKE_PREFIX_PATH=/opt/rocm-7.2.0` was the stale one), `pip cache purge`
  after.
- Ledger: wheel md5 `8795d6abca7e4d43c499e987f5c929c6` (sha256
  0a09c117…); lib md5 `461473a382b7975381eae5510046369a` **≠
  cdb74a5794fed2bdfec5103e085969c6 (the build-cache gate PASS)**; the
  venv-ar control lib md5 confirmed cdb74a5794 in the same check. Fresh venv
  `venv-r5b` (a copy of the venv-ar base — same python 3.14.8, same
  site-packages incl. mlx_lm 0.32.2 — with only the mlx wheel swapped; the
  system `python3.14 -m venv` create fails now (ensurepip missing), the wheel
  is unpacked into site-packages). Import OK with the env unset
  (`R5B IMPORT OK 0.32.3.dev20261128+b9cb137`, `ENV-SET: False`).
- **Behavioral confirmation of the built lib** (the interposer, the 16-token
  smoke): the fix lib does 7,428 `hipFreeHost` (the release churn) vs 0 in
  stock, the probe strings absent from the lib, the md5 of the 16-token leg
  bit-identical to the control smoke (3848086972…). **The built lib is
  behaviorally the release path.**

## 2. The gate-3 A/B (matched-clock, order-swappable, flock-held, box clean pre / inter-leg / post)

Session 20:13:30Z–20:44:55Z (one holder; the two earlier dispatches failed on
orch tooling — a `timeout` without `-k` on a D-state process, and a
command-substitution pipe held open by the clock sampler; both recorded, the
box clean before the successful dispatch). Order: control-first (samval-first).

| leg | env/lib | n | ms_step p50 (warmup-excl) | prefill | decode wall | total wall | md5 | rc |
|---|---|---|---|---|---|---|---|---|
| CTRL-M64 (20:13:47–20:19:11Z) | venv-ar, env unset (stock) | 64 | **2726.5** (min 1573.4 — the record 2693.4/2713.3 class) | 201.0 s | 175.1 s | 383.8 s | `387b252b…` (record match) | 0 |
| FIX-M64 (20:19:31–20:24:35Z) | venv-r5b, env unset (default on) | 64 | **1584.9** (min 1568.1, max 1709.8 — the 1582.7 shadow face reproduced, 6 narrow-margin steps) | 190.8 s | 101.6 s | 292.4 s | `387b252b…` (**bit-identical**) | **139** |
| CTRL-M128 (20:24:55–20:37:10Z) | venv-ar, env unset (stock) | 128 | **6361.6** (min 5748 — the degraded-clock class) | 201.2 s | 524.4 s | 733.9 s | `23558e8f…` | 0 |
| FIX-M128 (20:37:30–20:44:15Z) | venv-r5b, env unset (default on) | 128 | **1583.7** (min 1579.2, max 1593.8) | — | — | — | `23558e8f…` (**bit-identical**) | **139** |

**The gates, on the measured data:**

1. **The sync class drops to the shadow face: PASS.** The per-step device-
   sync wait total (the interposer, the 1 043-class in-step syncs):
   CTRL-M64 63.0 s/64 = **984 ms/step** vs FIX-M64 1.03 s/64 = **16.1
   ms/step** — a **61× per-step sync-class reduction**, the 16.1 ms/step
   face vs the 17.1 ms p50 shadow face (reproduced within 6%). The
   per-STEP reduction is real and the named lever; see the attribution
   correction below for what it is and is not.
2. **Wall ≥1.5x: NOT MET as written — and the shadow face itself is not
   ≥1.5x.** M64 wall ratio 383.8/292.4 = **1.31x** (the census shadow face
   was 381.9/298.4 = **1.28x** — the gate's 1.5x face was never in the data;
   the wall ratio is diluted by the shared prefill). The decode-only ratio is
   175.1/101.6 = **1.72x**, the per-step ratio 2726.5/1584.9 = **1.72x**
   (the 1.5x class IS met on the decode metric). M128: per-step
   6361.6/1583.7 = **4.02x** (the 3rd leg ran on the degraded-clock state —
   6.36 s/step min 5.75 — while the 4th leg ran at full step speed; the
   matched-clock claim is bounded by the per-step data, the clock sampler
   returned timestamps only — `rocm-smi --showclocks` produced no SCLK line in
   any sample, a tooling gap on the record).
3. **md5 bit-identical: PASS at M64 and M128** (`387b252b…` and
   `23558e8f…`, both arms, first100 + full). The token path is untouched by
   the default flip (no A2a near-tie check needed).
4. **The named finding (NEW, gate-4 class): the release path in the
   venv-r5b build segfaults (rc=139) in the post-decode artifact tail in
   3/3 legs** (the 16-token smoke, FIX-M64, FIX-M128 — all complete the
   full token count, the md5, and the artifact-tail crash before
   DONE-STATS; no artifacts written). This is the 27B shadow residual class
   (P2 terminal: "shadow 1.71x faster but segfaulted rc=139 in the
   post-decode artifact tail") surfacing on the 9B vehicle — in THIS build.
   The census shadow (the venv-ar lib + env-gated, the same code path)
   completed the 64-token leg clean (298.4 s). The build-vs-box-state
   attribution is OPEN (the same source path, a different build: the 11-27
   venv-ar build vs the 11-28 2.7-min fix build — or a box-state
   dependency); it is a named residue for RUN-6.

## 3. The 58× attribution, corrected (the per-call resolution)

The per-call census (the interposer `dqs` lines, the in-step decode syncs):

| quantity | CTRL-M64 | FIX-M64 |
|---|---|---|
| dqs (whole leg) | 84 784 | 52 144 |
| decode syncs / step | 1 029 | 628 |
| decode sync total / step | 984 ms | **16.1 ms** (61×) |
| decode sync dur: p50 / p90 / max | 2 104 / 4 511 469 / 6 875 303 µs | 2 855 / 95 961 / 215 048 µs |
| fast (<100 µs) | 0 | 0 |

**The per-call wait is NOT 58× in either direction** — both arms' in-step
syncs sit in the same 1–5 ms class (p50 2.1 vs 2.9 ms; zero fast syncs in
either arm, contradicting the "16.4 µs per call" figure). The 58× (run-4:
976 ms/step vs 17.1 ms/step) is a **per-STEP wait-total class**, driven by
(i) the per-step sync COUNT (1 029 vs 628 — the release path dispatches 39%
fewer in-step device syncs) and (ii) the average per-call duration within
the shared 1–5 ms class (957 µs vs 25.6 µs — the stock arm's distribution
has a long heavy tail the release arm's does not). The per-call 952 µs vs
16.4 µs figure was the per-step total divided by a fixed sync count — a
division artifact. The named finding stands in its corrected form: **the
per-step sync-wait class is the lever (984 ms → 16.1 ms, 61×), the per-call
wait is a shared 1–5 ms class, and the per-step count is 39% lower under
release.** (The 16-token smoke showed the same: 34 672 vs 21 616 dqs, the
same 1.60× count ratio.)

## 4. The state-dependence record (the box state, on the record)

The stock wall class is state-dependent on this box: 11-27 control 1.56
s/step; 18:30Z/18:56Z/19:12Z stock smokes (16-tok) 1.59–1.61 s/step;
20:13Z CTRL-M64 2.73 s/step (the record class, after the 25-min box idle
following the broken-session cleanup); 20:24Z CTRL-M128 6.36 s/step (the
degraded class). The per-step sync class (984 ms, 1 029 syncs) held across
the 2.73 and 6.36 s/step states; the non-sync share tracked the clock state.
The matched-clock claim for the M64 pair is bounded by the per-step + the
per-step-sync data (the clock sampler gap above).

## 5. The gate-4 landing (the named finding stands)

The fix (the release path, default-on) **removes the per-step sync wait
(61×) without breaking the token semantics (md5 bit-identical at M64 and
M128)** — but it carries the **post-decode artifact-tail crash (rc=139,
3/3 legs in this build; the 27B residual class)**. Per the gate: the named
finding stands, the OP-stance mitigation gets its mechanism-backed
presentation — **the env-gated release path on the standing venv-ar lib
(`MLX_ROCM_RELEASE_SHADOW=1`, the census-clean 9B vehicle record) is the
mitigation of record; the default flip on a fresh build is not yet
ship-able** (the artifact-tail crash + the open build-vs-state attribution)
— and RUN-6 proceeds. The 58× finding is banked in its corrected form
(per-step wait-total class, the per-call 1–5 ms shared class, the 39% count
reduction).
