# S5-2 run 9b step 1 — the quantized-gather restructure (leg 1+2 kernel restructure, leg 3 hoist) + build + matched-clock A/B

## The restructure (one leg, three named causes)

The CLOUDY ruling ordered a fix ticket addressing the three named causes in ONE restructure leg: (1) the dequant chain restructured (wider extraction from an LDS-staged copy), (2) the LDS-staged load pattern + occupancy re-derivation, (3) the per-call `xq81`/`hipMalloc` hoist. The kernel is `ggml_cuda_mmq_vec_dot_q2_K_file` (I=64, J=16, 4 warps x 32 threads = 128 threads/CTA, K-major 84-byte blocks, K=5120 = 20 x 256, each 256-K block reads one 84-byte superblock per CTA — all 128 lanes' 64 x-rows are a slice of one 256-N superblock, so a single 84-byte block serves the whole CTA per k).

**Leg 1 (the dequant chain) + leg 2 (the LDS-staged load + occupancy).** The pre-fix kernel did, per k, per lane: one 4B global load of `d/dmin` (@80), one 1B global load of the scale byte, and two 4B global loads of the code bytes (`b4a` = `blk + cbb + 8*h`, `b4b` = `blk + cbb + 8*h + 4`) — 4 x 128 = 512 global load instructions per 256-K block, no cross-iteration prefetch, and the ~27.7 KB per-CTA dynamic shared (the unused ~25 KB x-sram on the file path) limited occupancy to 2 CTAs/CU. The restructure:

- **Cooperative 2-block LDS staging.** A CTA-wide double-buffered `__shared__ uint8_t sblk[2][176]` holds TWO contiguous 84-byte blocks (168 B, padded to 176 B). The reason for two blocks: the pre-fix code-byte reads can extend past byte 83 into the next block (for cbb==64, h==2/3 the 8B read reaches up to byte 95), so staging both blocks makes the LDS copy byte-identical to the global the original reads (bit-identity by construction). Per k, 42 threads cooperatively load the 168 B with 42 x 4B loads (`tid < 42` loads `&sblk[buf][tid*4] = *(blk + tid*4)`) — the 84-byte block is 84-byte-strided (only 4B aligned, 84 % 16 == 4), so 16B global vectorization is not possible; the wider vectorization is on the LDS side. 42 load instructions vs the pre-fix 512 (21x fewer).
- **Double-buffered prefetch.** The first block is loaded into `sblk[0]` before the loop; per k, the dequant reads from `sblk[k & 1]`, then (if k+1 < 128) prefetches the next block into `sblk[(k+1) & 1]`, then one `__syncthreads` — the read of `sblk[k&1]` precedes the write to `sblk[(k+1)&1]` and the barrier, so overwriting `sblk[k&1]` on the next iteration is safe (the prior read is complete by the barrier).
- **Wider LDS extraction.** The code bytes are read as ONE 8B LDS read (`b8 = *(uint64_t*)(sb + cbb + 8*h)`; sb is 16B-aligned, cbb 16-aligned, 8h 8-aligned, so the 8B read is 8B-aligned) and split into b4a (low 32b) / b4b (high 32b) exactly as the two 4B global reads produced before (little-endian). `d/dmin` (4B @80) and the scale byte are read from the staged copy. The dequant arithmetic (same operation order, same operands) and the y-side / sum accumulation are unchanged. The dead `const int r = 8*h + l;` (computed but never referenced) is dropped.
- **Shared reduction + occupancy.** `mmq_get_nbytes_shared_file` (new, in `mmq.cuh`) returns `nbs_ids + GGML_PAD(nbs_y, nthreads*sizeof(int))` = `16*4 + GGML_PAD(16*192, 512)` = `64 + 3072` = 3136 B (the file path needs only ids + the y-tile; it does not use the ~25 KB x-sram). The x_file launch uses `nbytes_shared_file` (3136 B dynamic) instead of `nbytes_shared` (27712 B); the per-CTA shared is 3136 B dynamic + 352 B static (sblk) = 3488 B. The Q2_K fallback J=16 config row (the active `[cfgq2k]` row) occupancy is re-derived 2 -> 4 CTAs/CU (64 KB LDS / 3.5 KB ~ 18 by shared, wavefront/register-limited to 4 — a safe, spilling-free CTA boost). The non-file (prefill, x_file=false) path keeps the full 27712 B reservation, untouched.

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
