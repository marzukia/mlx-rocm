# T34XX DECODE-GAP L1 CENSUS — TERMINAL CARD (guest-a, 2026-11-29)

**Verdict: FACE REPRODUCES + L1 CENSUS COMPLETE + ROUTING FINDING.** G1 face (venv-baseline wheel d89fe540, label ON via the wheel-embedded label): median **42.45** (42.27/42.45/42.53,
≥ 40.0), **lossless 3/3** (all measured rounds byte-identical to the banked 42.3 reference
stream md5 `272fc82b…`), D1/D2/D3 = **96.9/86.3/98.1**, TPK **3.625** (all 3 rounds). L1
census (per-shape decode GEMM config + op count, the 42.3 face): **M=1 → qmv_wide 94,980
ops; M=4 → qmv_wide_mr3 142,784 + qmv_rows_msg 50,052 ops** (4 rounds; all bits=4 gs=64
trans=1 bias=1; configs below). G3 plain-AR control: **18.66 t/s** (256 tok, 53.59
ms/tok) → MTP K=3 speedup **2.26×**. **Finding (routing):** the 42.3 face (d89fe540) routes
27B-4bit decode GEMM through the qmm.hip QMV family (exact wmma-dense, the T3465 r2 F1
routing), while the HEAD-stash base — this leg's new wheel — defaults to the lossy
G64→Q4_K repack (mmq) routing and its stream diverges (ad1eb41a vs 272fc82b, FIRST20
identical); the 11-21 lib's `[dgemm]` label source is in NEITHER on-box tree (lost tree
state). Box restored byte-identical (13/13 files, M=13/untracked=69, venv d89fe540).

## 1. Box preflight (all green)

- ssh/gfx1201 RX 9070 XT, ROCm 7.2.0 toolchain (container mlx72, Up 7 days), serve vllm PID 425267/426079 health 200, GPU lock free, disk OK.
- Vehicle md5s: wrap `32dac05c`, gate `894099db` (t3298-k2arm-gate.py), prompt p4096,
  3552 driver `f97c63c8`, scope-pass `aafe1929`, hbm-probe `f039d7a4` — all unchanged.
- Venv (lib/python3.14/site-packages): libmlx.so **d89fe540**, core stub **10c1b831** —
  the 42.3-class baseline; ledger `636dc16b` (`/usr`).
- Shim: /tmp/hipblas-shim/cccl_shim.h **38b5bf51** (1367 B, mtime Nov 27 14:20 — matches
  the 11-21 record name; the 354 B "6f-shim" 93740cfc w311's build actually used is a
  recorded axis delta, see §9).
- rocm CL on disk **a27401bd** (recon CL with the per-TU shim line; 20cf80d aac3d304 is
  unbuildable in mlx72 — the w311 attempt-1 `_CCCL_DEVICE` class, recorded).
- Tree: 13 tracked M files (on-disk working state), 69 untracked.

## 2. 13-M backup → stash → build window

- Backup: all 13 M files + vendor.json content secured in
  `gauntlet-results/t34XX-decode-gap-l1-census/backups-13M/` (manifest
  `md5-pre-stash.txt`, 13 entries).
- Stash: 13 files → git HEAD via `docker exec mlx72` (root, /work); post-stash M=0,
  69 untracked. qmm.hip → `71508754`, mmq.hip → `c195f601` (HEAD).
- **vendor.json incident (recorded):** a failed box-user checkout reverted
  vendor.json to HEAD (`ee7d5555`) mid-stash (root-owned dir); pre-stash content
  `fd45efb5` secured in the backup and restored at termination.
- Label hunk: 12 sites in qmm.hip QMV region (deq-rocblas, lx, rows, mr2, dp4a, mr3p,
  mr3, wide, mr, tiled-4/8, warp/warpb), single lambda `qml1_label`, inert via
  per-call `getenv("MLX_MMQ_CFG")` gate + fprintf-to-stderr only (no code-path/alloc/
  compute change). Format: `[dgemm] M=%d N=%d K=%d bits=%d gs=%d trans=%d nb=%d
  bias=%d x=%s site=%s k=%s grid=%d,%d,%d block=%d,%d,%d lds=%zu`.
- Build window: 12 files at HEAD content + qmm.hip HEAD + hunk (`cdbd574d`) + CL
  a27401bd (build-window delta, = the on-disk pre-stash content) + shim 38b5bf51
  injected to container /tmp.
- **Build attempt 1** (the window): configure OK (5.5s, the w311 A2 class) but
  `make -j12` FAIL at the qmm.hip TU: 9× `called object type 'uint32_t' is not a
  function` — the hunk used `.x()/.y()/.z()` on `dim3`, which in this ROCm 7.2
  hip is plain `uint32_t` members, not methods. Hunk bug, not a tree trap.
- **Build attempt 2** (`.x()` → `.x` member access): **MAKE rc=0**, ~8 min
  (incremental; attempt 1 had already compiled most TUs).
- Wheel: `libmlx.so` **13900c6c106e7a10d62051924c4355c0** (216 MB) banked
  `/tmp/t34XX-l1-libmlx.so` + `/tmp/wheel.md5`. (The bld0 recipe builds the C++ lib;
  the venv core stub 10c1b831 stays — the w311-verified pattern.)

## 3. G1 face (label ON via the 11-21 wheel-embedded label; venv d89fe540)

Scope-pass official invocation verbatim (prewarm + 3 measured, S4VA-ON, chunk-512,
MTP K=3 arm, 256 max). Venv ledger PRE == POST (d89fe540/10c1b831).

| round | TOKS_S | GEN | D1/D2/D3 | TPK | lossless |
|---|---|---|---|---|---|
| 1 | 42.27 | 11.52 | 96.9/86.3/98.1 | 3.625 | YES (272fc82b) |
| 2 | 42.45 | 11.47 | 96.9/86.3/98.1 | 3.625 | YES |
| 3 | 42.53 | 11.45 | 96.9/86.3/98.1 | 3.625 | YES |

**G1 gate: PASS — median 42.45 ≥ 40.0, lossless 3/3, D 96.9/86.3/98.1, TPK 3.625.**
The 42.3-class face reproduces on the current box state.

## 4. G2 census arm (new wheel 13900c6c, label ON — MLX_MMQ_CFG=1)

Same invocation. Venv lib swapped (backup retained, d89fe540 banked first).

| round | TOKS_S | D1/D2/D3 | TPK | stream md5 |
|---|---|---|---|---|
| 1 | 42.08 | 96.9/86.3/98.1 | 3.625 | ad1eb41a |
| 2 | 42.24 | 96.9/86.3/98.1 | 3.625 | ad1eb41a |
| 3 | 42.21 | 96.9/86.3/98.1 | 3.625 | ad1eb41a |

Median 42.21 (same 42.3 class; −0.24 vs G1, 0.6%). FIRST20 identical to G1
(`576 295 295 3331 …`); the stream diverges AFTER token 20 — the routing finding, §5.
`[dgemm]` label volume on the new wheel: **0** (the label is not on the HEAD-base live
path — §5). Venv restored to d89fe540 after G2.

## 5. Routing finding (the L1 core)

1. **d89fe540 (the 42.3 face) contains BOTH labels**: the `[dgemm]` qmm.hip per-site
   label (this leg's hunk's exact format + site names — the T3388-kprof-era label) and
   the `[cfgq4k]` mmq.hip M=512 label. 5 label strings in the lib; the label source is
   in **neither** on-box tree (HEAD qmm `71508754` = 0 hits, on-disk qmm `ec2a8d53` = 0
   hits, both mmq variants = 0) — the 11-21 tree state that built d89fe540 is lost
   (consistent with the w311 card's "11-21 CL not fully named on the record" residual).
2. **The 42.3 face routes 27B-4bit decode GEMM through qmm.hip QMV** (evidence:
   `[dgemm]` M=1/M=4 lines fire in G1; `[cfgq4k]` fires M=512 prefill only).
3. **The HEAD-stash base (this leg's wheel) defaults to the lossy repack routing**: the
   HEAD qmm.hip repack gate is default-ON (`mmq_q4k_env` = 1 when the env is unset) →
   G2's 27B 4bit GEMM goes the G64→Q4_K repack (mmq) path — the T3469 lossy class
   (F1 mean_abs_rel 0.0687, the 96.6% error term) — which explains G2's stream
   divergence (ad1eb41a; FIRST20 identical, divergence after token 20; ad1eb41a not
   found in any fleet log — the pre-fix MTP stream is not banked by md5).
4. **The on-disk qmm.hip (ec2a8d53) is the T3465 r2 F1 fix**: the G64-affine-separate-
   bf16 class (the 27B layout) is HARD-ROUTED to the exact wmma-dense (QMV family) and
   the repack is FORCE-only (`MLX_ROCM_MMQ_Q4K_FORCE=1`). d89fe540's tree was on (or
   equivalent to) the fixed routing.
5. **Performance consequence: routing does not move the 42.3 class** — repack (G2 42.21) ≈ QMV (G1 42.45), D-accepts + TPK identical. The F1 fix is a losslessness fix, not a speed fix, on this box state.
6. `ad1eb41a` was not located in any fleet log/card (grep across
   gauntlet-results) — no banked md5 for the pre-fix MTP stream; attribution rests on
   the mechanism (3–4).

## 6. L1 census — decode GEMM per-shape config + op count (the 42.3 face, label ON)

Source: the G1 log (`g1-official.log`, 4 rounds = 1 prewarm 8-tok + 3 measured 487-tok).
`[dgemm]` volume: M=1 **94,980**, M=4 **192,836**, `[cfgq4k]` M=512 **12,832** (total
300,648 lines). All decode GEMM: bits=4 gs=64 trans=1 nb=1 bias=1 x=bf16.

**Per (M, site) — op count:**

| M | site | kernel | block | ops (4 rounds) | per round |
|---|---|---|---|---|---|
| 1 | wide | qmv_wide | 32,8,1 | 94,980 | 23,745 |
| 4 | mr3 | qmv_wide_mr3 | 32,16,1 | 142,784 | 35,696 |
| 4 | rows | qmv_rows_msg | 32,6,1 | 50,052 | 12,513 |

Step-normalized: M=1 steps ≈ 1,469 (8 + 3×487) → **64.7 GEMM/step**; M=4 verify steps
= 388 (3×128 + 4) → **497.0 GEMM/verify** (≈10.4 GEMM/layer on 48 layers); M=512:
3,208/round = 8 chunks × 401.

**Full per-shape census (count, shape, site, config; all 19 distinct rows):**

| count | M | N | K | site | grid | block |
|---|---|---|---|---|---|---|
| 49,664 | 4 | 17408 | 5120 | rows (rows_msg) | 726,1,0 | 32,6,1 |
| 37,400 | 1 | 1024 | 5120 | wide | 128,1,0 | 32,8,1 |
| 37,248 | 4 | 48 | 5120 | mr3 | 3,1,0 | 32,16,1 |
| 24,832 | 4 | 5120 | 6144 | mr3 | 320,1,0 | 32,16,1 |
| 24,832 | 4 | 5120 | 17408 | mr3 | 320,1,0 | 32,16,1 |
| 18,624 | 4 | 6144 | 5120 | mr3 | 384,1,0 | 32,16,1 |
| 18,624 | 4 | 10240 | 5120 | mr3 | 640,1,0 | 32,16,1 |
| 17,548 | 1 | 5120 | 10240 | wide | 640,1,0 | 32,8,1 |
| 12,416 | 4 | 1024 | 5120 | mr3 | 64,1,0 | 32,16,1 |
| 11,400 | 1 | 17408 | 5120 | wide | 2176,1,0 | 32,8,1 |
| 6,912 | 1 | 48 | 5120 | wide | 6,1,0 | 32,8,1 |
| 6,208 | 4 | 12288 | 5120 | mr3 | 768,1,0 | 32,16,1 |
| 5,700 | 1 | 5120 | 6144 | wide | 640,1,0 | 32,8,1 |
| 5,700 | 1 | 5120 | 17408 | wide | 640,1,0 | 32,8,1 |
| 3,456 | 1 | 6144 | 5120 | wide | 768,1,0 | 32,8,1 |
| 3,456 | 1 | 10240 | 5120 | wide | 1280,1,0 | 32,8,1 |
| 2,244 | 1 | 12288 | 5120 | wide | 1536,1,0 | 32,8,1 |
| 1,164 | 1 | 248320 | 5120 | wide | 31040,1,0 | 32,8,1 |
| 388 | 4 | 248320 | 5120 | rows (rows_msg) | 10347,1,0 | 32,6,1 |

Routing shape classes (as executed): M=1 → all `wide` (qmv_wide, incl. the N=248320
lm_head at grid 31,040); M=4 → `rows_msg` only for N ≥ 16384 (N=17408, N=248320),
else `mr3` (qmv_wide_mr3). N=48 = the gdn A/B class. N=248320 = lm_head.
`[cfgq4k]` M=512 (prefill, 12,832 ops = 8 chunks × 401/round): cc=16781825 J=128
nthreads=256 cfg.I=128 cfg.nthreads=256 nbytes=57856 nty=4 (ntx 80/48/40 by N).

## 7. G3 plain-AR control arm (venv d89fe540, label OFF, no MTP env, 1 tok/step)

Gate mode 0 (plain greedy, VERIFIES=0, no draft). Prewarm + 1 measured 256-token round.

- **TOKS_S = 18.66** (GEN 13.72 s / 256 tok) → **53.59 ms/token**; prewarm round
  20.85 t/s (8 tok). MTP K=3 speedup over plain AR: **2.26×** (42.21 vs 18.66 class).
- Stream banked `g3-plain-ar-stream.txt` md5 **67c51b59** (256 tok). FIRST20:
  `576 311 1405 295 3331 72 311 1405 295 3331 72 311 1405 295 3331 72 311 1405 295
  3331 72` — the degenerate `311 1405 295 3331 72` 5-token loop class (differs from
  the MTP-arm `64 3331` loop: the greedy path and the draft-verified path land on
  different loops on this prompt, both degenerate).
- Label-off check: 0 `[dgemm]` lines (inertness on the 42.3 wheel with the label
  gate unset).

## 8. Inertness

- Label hunk: per-call `getenv("MLX_MMQ_CFG")` gate + fprintf-to-stderr only; no
  code-path/alloc/compute change.
- Label ON (G2, 13900c6c): median 42.21 vs label-OFF-by-routing G1 42.45 (0.6% — the
  42.3 class, no measurable overhead; note the two arms differ in routing, §5).
- Label OFF (G3, d89fe540 with the wheel-embedded label): 0 lines, 18.66 t/s clean.

## 9. Box termination state (all restored, verified)

- **13/13 files byte-identical to pre-stash on-disk state** (md5-verified against
  `backups-13M/md5-pre-stash.txt`): qmm.hip `ec2a8d53`, mmq.hip `3883b4f5`, CL
  `a27401bd`, vendor.json `fd45efb5` (incident restored), + 9 (allocator.cpp/.h,
  device.cpp, mmq-config-rdna4.cuh, 3× r4d_gdn, 2× egg-info).
- Tree: **M=13, untracked=69** (build artifacts removed: build/a0ctl,
  a0ctl-cmake.log). Container /tmp shim copy left (matches host shim 38b5bf51 — the
  11-21-build-era state).
- Venv: **d89fe540 / 10c1b831** (G3 ledger PRE == POST; venv lib backup banked
  `venv-libmlx-so.bak`).
- Banked: `backups-13M/` (14 entries), `ref-alltoks-scopepass.txt` (272fc82b),
  g1/g2/g3 logs + nohup, `g3-plain-ar-stream.txt` (67c51b59), wheel
  `/tmp/t34XX-l1-libmlx.so` (13900c6c) + `/tmp/wheel.md5`.

## 10. Gaps / on the record

1. **The 11-21 label source is lost** (not in either on-box tree). A labeled 42.3-class
   wheel requires this leg's hunk (fixed version, `cdbd574d` base state) + the T3465 r2
   routing (on-disk qmm.hip `ec2a8d53`). The census data itself does not need a rebuild:
   it is complete from the G1 log (the 42.3 face with the wheel-embedded label).
2. **Shim axis (open, from w311):** this leg's wheel was built with 38b5bf51 (the
   11-21 record name) where d89fe540 was built with 93740cfc (the 6f-shim, the w311
   D3-collapse hypothesis axis). G1/G2 D-accepts matched (98.1 both) — no D3-class
   delta observed this leg; the axis stays on the record as unnamed-residual.
3. The G2 stream md5 `ad1eb41a` is not banked in any fleet log (no md5 record of the
   pre-fix MTP stream); attribution is by mechanism (§5), not by banked match.
4. M=2/3 (single-stream decode below the K=3 verify batch) did not occur in any arm
   this leg (the gate runs M=1 single-token + M=4 verify batches); the M=2–4 single-
   stream class is not censused on this model/protocol — M=1 and M=4 are the executed
   decode M classes.

## 11. Check line

- Persona-leak: 0 hits (diff-scope markdown, author field exempt).
- Line-wrap: 0 hits (diff-scope markdown, repo detector).
