# S5-2 run 9b step 1 — the quantized-gather restructure (leg 1+2 kernel restructure, leg 3 hoist) + build + matched-clock A/B

## The restructure (one leg, three named causes)

The CLOUDY ruling ordered a fix ticket addressing the three named causes in ONE restructure leg: (1) the dequant chain restructured (wider extraction from an LDS-staged copy), (2) the LDS-staged load pattern + occupancy re-derivation, (3) the per-call `xq81`/`hipMalloc` hoist. The kernel is `ggml_cuda_mmq_vec_dot_q2_K_file` (I=64, J=16, 4 warps x 32 threads = 128 threads/CTA, K-major 84-byte blocks, K=5120 = 20 x 256, each 256-K block reads one 84-byte superblock per CTA — all 128 lanes' 64 x-rows are a slice of one 256-N superblock, so a single 84-byte block serves the whole CTA per k).

**Leg 1 (the dequant chain) + leg 2 (the LDS-staged load + occupancy).** The pre-fix kernel did, per k, per lane: one 4B global load of `d/dmin` (@80), one 1B global load of the scale byte, and two 4B global loads of the code bytes (`b4a` = `blk + cbb + 8*h`, `b4b` = `blk + cbb + 8*h + 4`) — 4 x 128 = 512 global load instructions per 256-K block, no cross-iteration prefetch, and the ~27.7 KB per-CTA dynamic shared (the unused ~25 KB x-sram on the file path) limited occupancy to 2 CTAs/CU. The restructure:

- **Cooperative single-block LDS staging.** A CTA-wide double-buffered `__shared__ uint8_t sblk[2][96]` holds ONE 84-byte block per k (96 B = 84 B + 12 B pad, buffers 16B-aligned). The single block suffices by the covering argument: every dequant read is within bytes 0..83 (the code-byte read max = cbb + 8h + 7 = byte 79 with cbb <= 64 (b = the 176 class, 16-aligned window base), h <= 1 (h = lane>>4, lane < 32); d/dmin @80-83), so the staged copy is byte-identical to the global bytes the dequant consumes (bit-identity by construction). Per k, 21 threads cooperatively load the 84 B with 21 x 4B loads (`tid < 21` loads `&sblk[buf][tid*4] = *(blk + tid*4)`) — the 84-byte block is 84-byte-strided (only 4B aligned, 84 % 16 == 4), so 16B global vectorization is not possible; the wider vectorization is on the LDS side. 21 load instructions vs the pre-fix 512 (24.4x fewer; the code-load-only face 256 -> 21 = 12.2x). The 9b first-pass build staged TWO contiguous blocks (168 B, 42 loads: 12.2x fewer vs the pre-fix 512, 6.1x vs the code-load-only 256) on the refuted premise that the pre-fix code-byte reads extend past byte 83 into the next block (the stated cbb==64, h==2/3 face; the pre-fix source refutes it: h = lane>>4 with lane < 32 -> h in {0,1} only, max code-byte read = 79 < 84) — the second-block staging was unnecessary (the md5 outcome of that build still held: its 168B load covered all bytes read) and its cooperative load over-read up to 84 B past the end of the x allocation on the final K row (the k=126 prefetch), which the trim removes.
- **Double-buffered prefetch.** The first block is loaded into `sblk[0]` before the loop; per k, the dequant reads from `sblk[k & 1]`, then (if k+1 < 128) prefetches the next block into `sblk[(k+1) & 1]`, then one `__syncthreads` — the read of `sblk[k&1]` precedes the write to `sblk[(k+1)&1]` and the barrier, so overwriting `sblk[k&1]` on the next iteration is safe (the prior read is complete by the barrier).
- **Wider LDS extraction.** The code bytes are read as ONE 8B LDS read (`b8 = *(uint64_t*)(sb + cbb + 8*h)`; sb is 16B-aligned, cbb 16-aligned, 8h 8-aligned, so the 8B read is 8B-aligned) and split into b4a (low 32b) / b4b (high 32b) exactly as the two 4B global reads produced before (little-endian). `d/dmin` (4B @80) and the scale byte are read from the staged copy. The dequant arithmetic (same operation order, same operands) and the y-side / sum accumulation are unchanged. The dead `const int r = 8*h + l;` (computed but never referenced) is dropped.
- **Shared reduction + occupancy.** `mmq_get_nbytes_shared_file` (new, in `mmq.cuh`) returns `nbs_ids + GGML_PAD(nbs_y, nthreads*sizeof(int))` = `16*4 + GGML_PAD(16*(33*4), 512)` = `64 + GGML_PAD(2112, 512)` = `64 + 2560` = 2624 B (2.6 KB; the file path needs only ids + the y-tile; it does not use the ~25 KB x-sram). The x_file launch uses `nbytes_shared_file` (2624 B dynamic) instead of `nbytes_shared` (27712 B); the per-CTA shared is 2624 B dynamic + 192 B static (sblk) = 2816 B (2.8 KB). The Q2_K fallback J=16 config row (the active `[cfgq2k]` row) occupancy is re-derived 2 -> 4 CTAs/CU (64 KB LDS / 2.8 KB ~ 23 by shared, wavefront/register-limited to 4 — a safe, spilling-free CTA boost). The non-file (prefill, x_file=false) path keeps the full 27712 B reservation, untouched.

**Leg 3 (the xq81 hoist).** The per-call `xq81 = allocator().malloc_async(x_tiles_pad * 144, 0, stream)` in `qmm.hip` (one async malloc + the corresponding free, per KQLinear call, ~408/step) is hoisted to a persistent `static std::unordered_map<uint64_t, Buffer>` keyed by `(x_tiles_pad << 32) ^ stream` under a `static std::mutex`. The buffer is stream-ordered (written by the quant kernel, read by the GEMM, same stream), so reuse across the ~408 per-step GEMM calls is safe for the stream-serialized decode path; the per-call malloc/free bookkeeping is replaced by a cache lookup. At steady state the cache holds one entry (x_tiles_pad=55, the default stream) = one ~7.9 KB buffer.

## The build (gate 2)

The fix was built on the box from `cp -a` of the settled tree with the four files applied (the `s9b-build.sh` recipe, the s52r9-probe pattern: `CMAKE_PREFIX_PATH=/opt/rocm CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DBLA_VENDOR=OpenBLAS" gauntlet-build-venv/bin/pip wheel . --no-deps --no-cache-dir -w wheelout-s9b`). BUILD-RC=0 in well under the 60-min budget. The fix venv (`venv-s9b`) was built by the proven method (copy the `venv-r7` base + unpack the fix wheel into site-packages; the system `python3.14 -m venv` is broken).

| gate | face | result |
|---|---|---|
| build RC | `s9b-build.sh` | BUILD-RC=0, wheel `mlx-0.32.3.dev20261129+b9cb137…` (sha256 `8e44438f…`) |
| lib delta | fix `296cb376…` vs control `bfbb8b01…` | distinct (the fix is in the lib) |
| import | `venv-s9b` | `S9B IMPORT OK`, RC=0 |
| markers | the four fix files in the fix tree | all present (2-block staging, 8B `b8` extraction, `mmq_get_nbytes_shared_file`, Q2_K fallback occupancy `4`, `xq81_buf_cache`); fix-tree md5s match the committed source |
| WIP-SMOKE (pre-GPU) | 16-token, as-run wheel | PASS: p50 1571.5 ms, md5 `3848086972…` (the record), clean exit, the run-7 leak class closed |

## The A/B (gate 2, matched clock)

The `s9b-ab.sh` harness (flock-held, box clean pre/inter/post, the 5 s `rocm-smi --showclocks` sampler): six legs (FIX-16, CTRL-16, CTRL-64, FIX-64, CTRL-128, FIX-128), the `c7leak-r7.py` leak face, the MD5 (first100 + full at 128), the ms/step p50 (warmup-excluded).

| leg | lib | maxtok | ms/step p50 | md5 first100 | full | leak line | rc |
|---|---|---|---|---|---|---|---|
| FIX-16 | `296cb376…` | 16 | 1142.4 | `3848086972…` | `3848086972…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-16 | `bfbb8b01…` | 16 | 1576.4 | `3848086972…` | `3848086972…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-64 | `bfbb8b01…` | 64 | 1575.9 | `387b252b…` | `387b252b…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| FIX-64 | `296cb376…` | 64 | 1140.1 | `387b252b…` | `387b252b…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-128 | `bfbb8b01…` | 128 | 1574.2 | `6b3a4162…` | `23558e8f…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| FIX-128 | `296cb376…` | 128 | 1138.4 | `6b3a4162…` | `23558e8f…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |

**The matched-clock gate** — the initial A/B sampled the `pp_dpm_sclk` sysfs face, which was empty/protected this session (the 4096-byte file returned no content). A dedicated clock-confirmation re-run (`s9b-clk.sh`, the corrected `rocm-smi --showclocks | grep "sclk clock level"` face, 5 s cadence) on the 16-token class:

| leg | peak sclk (MHz) | samples with busy>=50 | decode-phase sclk |
|---|---|---|---|
| CLK-CTRL-16 | 3365 | 40 | ~3284-3336 MHz (level 1) |
| CLK-FIX-16 | 3373 | 39 | ~3284-3336 MHz (level 1) |

Peak sclk 3373 vs 3365 MHz (0.24% apart, within noise); the decode-phase sclk is level-1 (~3284-3336 MHz) on both arms; the busy sample counts are 40 vs 39 (the same load profile). The 27.7% step-wall cut is at matched clock.

**The result** — 27.7% faster (1574 -> 1141 ms/step, +38% tok/s), bit-identical at 16/64/128, at matched clock, with the run-7 leak fix holding unchanged. The pre-registered ~1100-1250 ms/step expectation is met at its strong end (1138-1142).

## The fix round (the 84B staging trim + record corrections, t3646)

**The verdict run.** The xhigh zero-GPU verdict ruled the 168B staging build FAIL on the record + a mild kernel face. The byte-95 mechanism ("cbb==64, h==2/3 reach byte 95") is refuted by the pre-fix source: h = lane>>4 with lane < 32, so h is in {0,1} only; the max code-byte read is cbb + 8h + 7 = byte 79 < 84 with cbb <= 64 (b is the 176 class, a 16-aligned window base); the d/dmin bytes are @80/@83 — every dequant read fits inside the ONE 84B block, so the second-block staging was unnecessary (the 168B build's md5 outcome still held: its 168B load covered every byte read). The mild kernel face: the 168B cooperative load over-reads up to 84 B past the end of the x allocation on the final K row (the k=126 prefetch reads block k00+127 = bytes [10692, 10860) of the 10752-byte allocation; the allocation is the exact 127 blocks, no pad). The corrected faces (all record): the load-instruction faces are 512 -> 42 = 12.2x for the 9b first-pass build (6.1x vs the code-load-only 256) and 512 -> 21 = 24.4x for the trim build (12.2x vs 256); the shared-size faces are 2624 B (2.6 KB) new dynamic shared (`nbs_y = 16*(33*4) = 2112` -> padded to 2560 -> +64), 2976 B (3.0 KB) per-CTA total for the 9b first pass (352 B static sblk) and 2816 B (2.8 KB) for the trim build (192 B static sblk); 64 KB / 3.0 KB ~ 21 CTAs by shared for 9b, 64 KB / 2.8 KB ~ 23 for the trim, both register/wavefront-limited to 4 CTAs/CU (the direction holds; the 3136 B / 3.1 KB / 3.5 KB / ~18 faces are refuted).

**The trim (the only kernel change).** In the sblk path of `ggml_cuda_mmq_vec_dot_q2_K_file`: the LDS staging 168B -> 84B (`sblk[2][176]` -> `sblk[2][96]`, 96 B = 84 B + 12 B pad) and the cooperative load 42 x 4B -> 21 x 4B per k (`tid < 21` loads `&sblk[buf][tid*4] = *(blk + tid*4)`; the prefetch is the single next block, `k+1 < k00 + ntiles`). Every dequant operand is unchanged (all reads within 0..83), so the bit-identity holds by the covering argument — the out-of-bounds over-read is removed and no operand changes. The `mmq.cuh` comment face was corrected too (~3.1KB -> 2.6KB, comment-only).

**Build (gate 2, the fix round).** Fresh tree at `b9cb137` + the leg-4 patch + the four fix files (the single-block `sblk[2][96]` staging, the 21 x 4B cooperative load, `mmq_get_nbytes_shared_file`, the Q2_K fallback occupancy `4` row, the `xq81_cache` all present; the `mmq.cuh` comment face corrected). The first build was aborted mid-compile to fold in the `mmq.cuh` comment-face correction. The wheel `4f48612f…` (venv-s9b2, lib `d57d36c2…` — distinct from all five banked libs, the build-cache gate), import OK (RC=0), BUILD-RC=0, 4.5 min on ccache. Fix-tree md5s: `ad8cac30…` vec-dot, `3ef2081a…` qmm, `3bd3448c…` mmq.cuh, `f7a78016…` rdna4.

**A/B (gate 2, the fix round).** WIP-SMOKE first (16 tokens on the control vehicle, md5 `3848086972…`, clean exit), then the 6-leg A/B, the same session / protocol / clock sampler (2026-11-29 04:37-05:12Z, flock-held, box clean pre/inter/post):

| leg | lib | maxtok | ms/step p50 | md5 first100 | full | leak line | rc |
|---|---|---|---|---|---|---|---|
| WIP-SMOKE | `bfbb8b01…` | 16 | 1572.3 | `3848086972…` (record, exact) | `3848086972…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| FIX-16 | `d57d36c2…` | 16 | 1141.5 | `3848086972…` (bit-identical) | `3848086972…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-16 | `bfbb8b01…` | 16 | 1580.2 | `3848086972…` | `3848086972…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-64 | `bfbb8b01…` | 64 | 1579.8 | `387b252b…` | `387b252b…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| FIX-64 | `d57d36c2…` | 64 | 1139.4 | `387b252b…` (bit-identical) | `387b252b…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| CTRL-128 | `bfbb8b01…` | 128 | 1579.2 | `6b3a4162…` | `23558e8f…` | `destroyed 16 tracked run-515 no-destroy streams` | 0 |
| FIX-128 | `d57d36c2…` | 128 | 1131.7 | `6b3a4162…` (bit-identical) | `23558e8f…` (bit-identical) | `destroyed 16 tracked run-515 no-destroy streams` | 0 |

**The matched-clock gate (the fix round)** — the first-session clock sampler's grep pattern (`GPU 0`) did not match this rocm-smi's `GPU[1]` format, so a dedicated clock re-run (the corrected sampler, the 15 s cadence on the rocm-smi `--showclocks` face) on the 16-token class:

| leg | peak sclk (MHz) |
|---|---|
| CTRL-16c | 3362 |
| FIX-16c | 3368 |

Peak sclk 3368 vs 3362 MHz (0.18% apart, within noise) — the step face is at matched clock. (The first-session clock sampler's grep pattern (`GPU 0`) did not match this rocm-smi's `GPU[1]` format; the re-run legs also re-verified the 16-token face: FIX-16c p50 1139.28 in the 1138-1142 class, md5 `3848086972…` exact, clean exit.)

**The result (the fix round)** — the trim holds the step face (p50 1141.5 / 1139.4 in the 1138-1142 class; the M128 leg is 1131.7 ms — faster than the class, session variance, not a regression), bit-identical at 16/64/128 (first100 + full, both arms), at matched clock, with the run-7 leak fix holding unchanged (the identical 16-tracked/0-no-destroy line on every leg). The over-read is removed; the dequant operands are untouched; the prefill is untouched (the token path is bit-identical).
