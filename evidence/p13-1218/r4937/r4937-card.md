# R4937 route-selection minimal rebuild card

Run 4937 is the continuation of run 4936 (terminal VOID WITH RERUN under
RULING-4803 at f5cdc869). It executes the next ROI lever rerun authorized
by Cloudy urgent order and operator 1587808021705392169, under RULING-4802.

## Provenance

- Record branch candidate/r242-repeat-control; base head 46018929
  1804f9348986b046d8d41b5131d06084, verified against hosted GitHub and the
  bare mirror at dispatch. PR #23 open at 1aea7c32ca6caf222461c09082c18c3a3a0e1d02;
  no second PR opened.
- Source ruling: RULING-4802 (run 4929 final terminal) at 46018929;
  RULING-4803 (run 4936 mem-soft terminal) at f5cdc869.
- Salvage ref fleetwork-salvage/4936 = 170d3b631232cc83ea6d5d83c503957eb9c38f9c
  preserved, untouched.
- Box marzuki-neon, GPU lock /var/tmp/gpu.lock.1 checked free before launch;
  no other driver or battery process active (no duplicate execution); the
  lock was held by the driver for the whole session.

## Builds (each names its single tree head and diff file list)

- Base tree /var/tmp/r4937-base: head 46018929, clean, no diff files.
  Wheel mlx==0.32.3.dev20261230+46018929; libmlx.so md5
  e9d2de8f48bea92d2fb6d91f85cc6f98. CMAKE_ARGS: -DMLX_BUILD_ROCM=ON
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm
  -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma.
- Cand tree /var/tmp/r4937-cand: head 46018929, diff file list:
  mlx/backend/rocm/quantized/qmm.hip (23 insertions, 2 deletions, the
  471177ee route-selection hunk, single file). Wheel
  mlx==0.32.3.dev20261230+46018929; libmlx.so md5
  367224980daf81f30afd86b97ca6003a.
- Both wheels verified to export the rocm decode_arena symbols (7 each)
  before launch. No stale build tree reused; the 5482b147 r4929 trees with
  uncommitted edits were not used.
- The battery tool ran from a scratch shim (harness copy plus one pinned
  EXPECTED_SO_MD5 line per arm); both build trees stayed at their named
  heads with the named diff lists.

## Protocol

- Five rounds per arm, arm order rotated (r1 base->cand, r2 cand->base,
  ...). Same harness, weights, prompts, windows, device (ROC_VISIBLE
  0, gfx1201) and environment in every arm: the frozen-pin banked-board
  regime (path trace + fused staging + dequant cache cap), the probe and
  battery pop the cache var (default-pin leg), as the banked board ran.
- Legs per arm per round: window-A probe (7 faces, 10 reps, 1-token
  identity), seven-face decode battery (10 reps, 512-token generation),
  MTP speculative k=1/2/3 (5 measured runs each, 256-token full leg,
  255/(full-pre) tok/s).
- Requested-n matches the loop definition: windowA = 2 arms x 5 rounds x 7
  faces = 70, battery = 70, MTP = 2 arms x 5 rounds x 3 k x 5 runs = 150.
  The driver counted windowA=70/70 battery=70/70 mtp=150/150.

## Driver stamps

- START 2026-12-30T05:21:22Z, COUNT 2026-12-30T07:41:11Z,
  DONE 2026-12-30T07:41:11Z, FINALIZE rc=0 2026-12-30T07:41:11Z.
  See driver.log (START and DONE stamps, per-arm per-leg rc lines).

## Gates

- Window-A exactness (banked reference exemplar): stream_8 and tokens_8
  match the banked board on all 7 faces in both arms. prompt_sha256
  matches on 6 of 7 faces; llama32-3b prompt_sha256 differs from the
  banked value in both arms identically (banked reference drift, not an
  arm difference). logits_sha256 differs from the banked value on all 7
  faces in both arms (as in the r4929 repaired analysis; recorded, not
  an arm difference).
- Window-A base-vs-cand exactness: stream, tokens and logits identical
  between arms on all 7 faces.
- Battery stream gate: base-vs-cand stream match true on 5 of 7 faces;
  false on gemma-4-e4b and nemotron-e4b (the route change alters the
  token stream on these two faces; preserved negative faces).
- MTP stream gate: base-vs-cand stream match true on k=1, k=2, k=3.
- The performance claim below is made only on legs whose exactness gate
  passed (the gated verdict).

## Verdict (no performance pass)

- Raw verdict: no gains; regressions gemma-4-e4b/wa +2.319% (bar 2.199%),
  gemma-4-e4b/battery +10.778% (bar 4.540%), nemotron-e4b/battery +10.895%
  (bar 1.577%).
- Gated verdict (exactness gates resolved first): no gains; one regression
  gemma-4-e4b/wa +2.319% (bar 2.199%). The two battery regressions are
  excluded by the battery stream gate (negative faces).
- All other faces and all three MTP legs are neutral:
  llama32-3b wa +0.130% / bat -0.016%, llama31-8b wa +0.184% / bat
  +0.083%, mistral-7b wa -0.031% / bat +0.015%, phi4-mini wa +0.201% /
  bat -0.035%, qwen35-4b wa -0.148% / bat -0.014%, mtp k1 +0.025% / k2
  +0.016% / k3 -0.006% (all within bars, stream match true).
- MTP anchors: cand 25.7% of k1 anchor, 22.7% of k2, 20.1% of k3.

## Deliverables

- analysis.json: finalizer rc=0, zero read errors, requested-n 70/70/150.
- Raw payloads: 823 files, 8309125922 bytes, windowA=70 battery=70
  mtp=150 JSON, md5 manifest raw-manifest.json, banked in the
  fleetwork-salvage/4937 ref (salvage.tar).
- Stream and logits hashes: per-face output_gate in the 70 window-A
  payloads; per-rep stream_sha in the 70 battery payloads; stream_sha in
  the 150 MTP payloads.
- Smoke: 3 phases x 2 arms all rc=0 (window-A probe, one battery face,
  MTP warmup) before the driver launch.
- Targeted tests (47 methods per arm, 120 s cap, crash-isolated, run
  alongside the driver as in r4929): base total=47 pass=19 skip=2 fail=26
  (identical aggregate to the r4929 base arm); cand total=47 pass=18
  skip=2 fail=27 (identical aggregate to the r4929 cand arm). Flaky
  individual methods differ run to run under GPU contention; the
  base-vs-cand comparison is like-for-like.
- ruff check: All checks passed on both trees.
- ruff format --check: 3674 files already formatted on both trees.
- Reference exemplar: the base arm reproduces the banked board stream_8
  and tokens_8 on all 7 faces, establishing the base wheel as the
  known-good reference for the cand comparison.

## Files

- driver.log, finalize.log, analysis.json, raw-manifest.json
- r4937-driver.sh, r4937-runner-arm.sh, r4937_mtp_leg.py,
  r4937_finalize.py, r4937-test-runner.sh, smoke.sh,
  r4937-build.sh, r4937-build-cand.sh, cand.patch, banked-board.json
- tests-base-summary.txt, tests-cand-summary.txt
- r4937-build-base.log, r4937-build-cand.log, smoke-outer.log
