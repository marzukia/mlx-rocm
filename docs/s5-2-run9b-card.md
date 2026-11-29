# S5-2 run 9b — card: the quantized-gather restructure fix leg + the 84B staging trim fix round (all gates PASS)

**Verdict: the restructure WORKS and is bit-lossless — the Q2_K file-vecdot decode GEMM drops from the 1574 ms/step vehicle class to the 1138-1142 ms/step class (a ~27.7% step-wall cut, +38% tok/s), the md5 is bit-identical at 16/64/128 tokens on both arms (first100 + full at 128), the win is at matched clock, and the run-7 leak fix holds unchanged (the clean exit prints the identical `destroyed 16 tracked run-515 no-destroy streams` on every leg, 0 no-destroy). The pre-registered expectation (~1100-1250 ms/step) is met at its strong end. The fix round (the 84B staging trim) holds the step face and the bit-identity (the data table below). All three named causes were addressed in one restructure leg: (1) the dequant chain restructured to extract from a CTA-wide double-buffered LDS copy instead of the per-lane serial global re-reads, (2) the 84B block loaded cooperatively (one 84B block per k, 21 x 4B, 24.4x fewer load instructions than the 128-lane x 4B; 12.2x vs the code-load-only 256) and double-buffered (one `__syncthreads` per k) with the per-CTA dynamic shared cut from ~27.7 KB to 2.6 KB and the Q2_K fallback J=16 occupancy re-derived 2 -> 4 CTAs, (3) the per-call `xq81` hipMalloc hoisted to a persistent (size, stream) buffer cache. The bit-identity held by the covering argument: every dequant read is within bytes 0..83 (max code-byte read = cbb + 8h + 7 = byte 79 with cbb <= 64, h <= 1 (h = lane>>4, lane < 32); d/dmin @80-83), so the single staged 84-byte block is byte-identical to the global bytes the dequant consumes (the 9b first-pass build had staged TWO blocks (168 B) on a refuted premise (the cbb==64, h==2/3 byte-95 face) — the staging was unnecessary and its cooperative load over-read up to 84 B past the end of the x allocation on the final K row, which the trim removes). All gates PASS.**

## The gates, on the matched-clock data (session 2026-11-29 02:37Z – 03:33Z, one flock-held holder, box clean pre/inter/post; the 5 s sampler on the rocm-smi sclk face, the pp_dpm_sclk sysfs face was empty/protected this session; the 9B vehicle of the lane docs = the 27B Q2_K weights, the alias of record)

| leg | venv / lib | maxtok | ms/step p50 | md5 first100 | full | exit | rc |
|---|---|---|---|---|---|---|---|
| WIP-SMOKE | venv-r7 `bfbb8b01…` | 16 | 1571.5 | `3848086972…` (record, exact) | `3848086972…` | clean | 0 |
| FIX-16 | venv-s9b `296cb376…` | 16 | **1142.4** | `3848086972…` (**bit-identical**) | `3848086972…` | clean | 0 |
| CTRL-16 | venv-r7 `bfbb8b01…` | 16 | 1576.4 | `3848086972…` | `3848086972…` | clean | 0 |
| CTRL-64 | venv-r7 `bfbb8b01…` | 64 | 1575.9 | `387b252b…` | `387b252b…` | clean | 0 |
| FIX-64 | venv-s9b `296cb376…` | 64 | **1140.1** | `387b252b…` (**bit-identical**) | `387b252b…` | clean | 0 |
| CTRL-128 | venv-r7 `bfbb8b01…` | 128 | 1574.2 | `6b3a4162…` | `23558e8f…` | clean | 0 |
| FIX-128 | venv-s9b `296cb376…` | 128 | **1138.4** | `6b3a4162…` (**bit-identical**) | `23558e8f…` (**bit-identical**) | clean | 0 |

1. **WIP-SMOKE (before GPU investment): PASS** — 16-token decode on the as-run wheel, p50 1571.5 ms, md5 exact to the banked 16-token record (`3848086972…`), clean exit (the run-7 leak class stays closed, `destroyed 16 tracked run-515 no-destroy`), box clean pre/post.
2. **Build gate: PASS** — fix lib md5 `296cb376…` != control `bfbb8b01…`, import OK (`S9B IMPORT OK`, RC=0), BUILD-RC=0, the four fix files applied with markers present (the 2-block `sblk[2][176]` staging, the 8B `b8` extraction, `mmq_get_nbytes_shared_file`, the Q2_K fallback occupancy `4`, the `xq81_buf_cache`), the fix-tree md5s match the committed source (`7d6f1497…` vec-dot, `3ef2081a…` qmm).
3. **The A/B (matched clock, same harness/env): PASS** — the per-step face 1138.4 / 1140.1 / 1142.4 ms (M128 / M64 / M16) vs the control 1574.2 / 1575.9 / 1576.4 ms = a 27.7% step-wall cut; both arms on the file path (the same `[cfgq2k] J_best=16 cfg.I=64 nthreads=128` line), the same clock state (peak sclk 3373 vs 3365 MHz, the decode-phase sclk ~3284-3336 MHz on both; 40 vs 39 samples at busy>=50), box clean pre/inter/post.

## The fix round (the 84B staging trim + record corrections, t3646)

**Fix-round verdict: PASS.** The xhigh zero-GPU verdict run ruled the 168B staging build FAIL on the record and a mild kernel face. The byte-95 mechanism ("cbb==64, h==2/3 reach byte 95") is refuted by the pre-fix source: h = lane>>4 with lane < 32, so h is in {0,1} only; the max code-byte read is cbb + 8h + 7 = byte 79 < 84 with cbb <= 64 (b is the 176 class, a 16-aligned window base); the d/dmin bytes are @80/@83 — every dequant read fits inside the ONE 84B block, so the second-block staging was unnecessary (the 168B build's md5 outcome still held: its 168B load covered every byte read). The mild kernel face: the 168B cooperative load over-reads up to 84 B past the end of the x allocation on the final K row (the k=126 prefetch reads block k00+127 = bytes [10692, 10860) of the 10752-byte allocation; the allocation is the exact 127 blocks, no pad — the 16-byte-per-read over-read is benign, the 84-byte-per-thread over-read on the last 21 threads is out-of-bounds). The trim (the only kernel change in this round, in the sblk path of `ggml_cuda_mmq_vec_dot_q2_K_file`): the LDS staging 168B -> 84B (`sblk[2][176]` -> `sblk[2][96]`, 96 B = 84 B + 12 B pad) and the cooperative load 42 x 4B -> 21 x 4B per k — 24.4x fewer load instructions vs the pre-fix 512 (12.2x vs the code-load-only 256). Every dequant operand is unchanged (all reads within 0..83), so the bit-identity holds by the covering argument. The `mmq.cuh` comment face was corrected too (~3.1KB -> 2.6KB, comment-only). (The 9B vehicle of the lane docs = the 27B Q2_K weights; the alias of record.)

**Corrected faces (all record, of record in this PR).** The load-instruction faces: 512 -> 42 = 12.2x for the 9b first-pass build (6.1x vs the code-load-only 256), 512 -> 21 = 24.4x for the trim build (12.2x vs 256); the "21x" face is refuted. The shared-size faces: the new DYNAMIC shared is 2624 B (2.6 KB) (`nbs_y = 16*(33*4) = 2112` -> padded to 2560 -> +64); the per-CTA total is 2976 B (3.0 KB) for the 9b first pass (352 B static sblk) and 2816 B (2.8 KB) for the trim build (192 B static sblk); 64 KB / 3.0 KB ~ 21 CTAs by shared for 9b, 64 KB / 2.8 KB ~ 23 for the trim — both register/wavefront-limited to 4 CTAs/CU (the direction holds; the 3136 B / 3.1 KB / 3.5 KB / ~18 faces are refuted).

### Fix-round data (trim build, venv-s9b2, lib `d57d36c2`, wheel `4f48612f`, the same 6 legs + the WIP-SMOKE gate, 2026-11-29 04:37-05:12Z; the 9B vehicle of the lane docs = the 27B Q2_K weights, the alias of record)

| leg | venv / lib | maxtok | ms/step p50 | md5 first100 | full | exit | rc |
|---|---|---|---|---|---|---|---|
| WIP-SMOKE | venv-r7 `bfbb8b01…` | 16 | 1572.3 | `3848086972…` (record, exact) | `3848086972…` | clean | 0 |
| FIX-16 | venv-s9b2 `d57d36c2…` | 16 | **1141.5** | `3848086972…` (**bit-identical**) | `3848086972…` | clean | 0 |
| CTRL-16 | venv-r7 `bfbb8b01…` | 16 | 1580.2 | `3848086972…` | `3848086972…` | clean | 0 |
| CTRL-64 | venv-r7 `bfbb8b01…` | 64 | 1579.8 | `387b252b…` | `387b252b…` | clean | 0 |
| FIX-64 | venv-s9b2 `d57d36c2…` | 64 | **1139.4** | `387b252b…` (**bit-identical**) | `387b252b…` | clean | 0 |
| CTRL-128 | venv-r7 `bfbb8b01…` | 128 | 1579.2 | `6b3a4162…` | `23558e8f…` | clean | 0 |
| FIX-128 | venv-s9b2 `d57d36c2…` | 128 | **1131.7** | `6b3a4162…` (**bit-identical**) | `23558e8f…` (**bit-identical**) | clean | 0 |

Clock (the rocm-smi face, the 15 s sampler, peak sclk per arm): FIX 3368 vs CTRL 3362 MHz — matched within 0.18% (the clock re-run legs FIX-16c / CTRL-16c, 29/30 samples; the first-session sampler's `GPU 0` grep pattern did not match this rocm-smi's `GPU[1]` format — the two clock faces come from the dedicated clock re-run, same venvs, same leg, same protocol; the re-run legs also re-verified the 16-token face: FIX-16c p50 1139.28 in the 1138-1142 class, md5 `3848086972…` exact, clean exit).

1. **WIP-SMOKE (before GPU investment): PASS** — 16-token decode on the as-run wheel, p50 1572.3 ms, md5 exact to the banked 16-token record (`3848086972…`), clean exit (the run-7 leak class stays closed, `destroyed 16 tracked run-515 no-destroy`), box clean pre/post.
2. **Build gate: PASS** — the trim lib md5 `d57d36c2…` is distinct from all five banked libs (`cdb74a57…` / `461473a3…` / `bfbb8b01…` / `6969f668…` / `296cb376…` — the build-cache gate), import OK (RC=0), BUILD-RC=0, the four fix files applied with markers present (the single-block `sblk[2][96]` staging, the 21 x 4B cooperative load, `mmq_get_nbytes_shared_file`, the Q2_K fallback occupancy `4`, the `xq81_cache`), the fix-tree md5s match the committed source (`ad8cac30…` vec-dot, `3ef2081a…` qmm, `3bd3448c…` mmq.cuh, `f7a78016…` rdna4).
3. **The A/B (matched clock, same harness/env): PASS** — the per-step face 1141.5 / 1139.4 ms (M16 / M64) in the 1138-1142 class; the M128 leg is 1131.7 ms — faster than the class (session variance), not a regression; vs the control 1580.2 / 1579.8 / 1579.2 ms; both arms on the file path (the same `[cfgq2k] J_best=16 cfg.I=64 nthreads=128` line), the same clock state (peak sclk 3368 vs 3362 MHz from the clock re-run, 0.18% apart), box clean pre/inter/post.
4. **MD5 3 depths (both arms): PASS** — first100 + full bit-identical at 16 (`3848086972…`), 64 (`387b252b…`), 128 (`6b3a4162…` / `23558e8f…`).

### Protocol record (the box sequence, t3644 oracle + t3646 fix round)

- **t3644 (the pre-fix oracle re-run)** — completed 04:03Z (rc 0, the box lock free before the fix-round session start; no wait).
- **t3646 (the fix round)**: the trim build 04:27-04:34Z (the first build was aborted mid-compile to fold in the `mmq.cuh` comment-face correction; final lib `d57d36c2`, wheel `4f48612f`, 4.5 min on ccache); the 7-leg A/B session 04:37-05:12Z under flock (the box clean before / between / after every leg, 20 x 2 s settle polls); the clock re-run 05:31-05:39Z (the FIX-16c / CTRL-16c legs, the corrected 15 s sampler; the first-session sampler's `GPU 0` pattern did not match this rocm-smi's `GPU[1]` format). The md5 first100 + full on every leg; the p50/p95 from the `MS-STEP` line; the leak line from the exit; the clock peak from the 15 s rocm-smi sampler.
- **9b (t3638, the first-pass build, banked)**: build 02:59-03:26Z, the 6-leg A/B session 03:26-04:02Z under flock (the box clean before / between / after every leg, 20 x 2 s settle polls). The md5 first100 + full on every leg; the p50/p95 from the `MS-STEP` line; the leak line from the exit; the clock peak from the 15 s rocm-smi sampler.

## The scope items, landed

- **The restructure (leg 1 + 2)** — step 1 (`docs/s5-2-run9b-step1-fix-ab.md`): the `ggml_cuda_mmq_vec_dot_q2_K_file` restructure (the 84B block staged into a CTA-wide double-buffered LDS `sblk[2][96]`, loaded cooperatively with 21 x 4B loads — 24.4x fewer load instructions than the 128-lane x 4B serial re-reads (12.2x vs the code-load-only 256) — and double-buffered with one `__syncthreads` per k; the dequant extracts from LDS with one 8B read split into b4a/b4b; the per-CTA dynamic shared cut to `mmq_get_nbytes_shared_file` = ids + y-tile = 2624 B (2.6 KB), dropping the ~25 KB unused x-sram for the file path; the per-CTA total 2816 B (2.6 KB dynamic + 192 B static sblk); the Q2_K fallback J=16 occupancy 2 -> 4) + the `xq81` hoist (leg 3).
- **The bit-identity argument** — the staged 84B copy is byte-identical to every global byte the dequant consumes (all reads within bytes 0..83: max code-byte read = 79, d/dmin @80-83), so every operand the dequant is identical (the covering argument); the dequant arithmetic (same operation order, same operands) and the y-side / sum accumulation are unchanged.

## The gates passed (the card's closing line)

- **gate (a) BIT-IDENTITY** — md5 bit-identical 16/64/128, both arms, first100 + full at 128: `3848086972…` / `387b252b248fb4bbdc449ab0344204bb` / `23558e8ff3bebe180903f8553af85494`. **PASS.**
- **gate (b) STEP-WALL (the pre-registered ~1100-1250 face)** — the fix arm's p50 = 1142.4 / 1140.1 / 1138.4 ms (M16 / M64 / M128), a 27.7% cut, in the pre-registered band at its strong end. **PASS.**
- **gate (c) MATCHED-CLOCK + LEAK** — peak sclk 3373 vs 3365 MHz (0.24%); the clean exit prints the identical `destroyed 16 tracked run-515 no-destroy streams` on every leg (0 no-destroy) — the run-7 leak fix holds, the `xq81` cache introduces no new tracked-stream leak. **PASS.**
- **parity (the 05:13Z op ruling)** — the token path is untouched (bit-identical); the measured decode metric is not regressed (it is the fix target). **PASS.**

## Residues (banked, not gate-blocking)

- The **pp_dpm_sclk / pp_dpm_mclk sysfs face was empty/protected in both sessions** (the 4096-byte file returned no content; the root-owned face); the in-run clock state was framed at the rocm-smi `sclk clock level` + `busy` face on every leg (the matched-clock gate closed on the peak-sclk 3373 vs 3365 MHz comparison + the decode-phase sclk ~3284-3336 MHz on both arms, 9b; the 3368 vs 3362 MHz peak comparison from the clock re-run, fix round).
- The **first-session clock sampler's grep pattern (`GPU 0`) did not match this rocm-smi's `GPU[1]` format** — the fix-round clock faces come from the dedicated clock re-run (FIX-16c / CTRL-16c, same venvs / leg / protocol); the re-run sampler parses the `--showclocks` `GPU[n]` lines directly.
- The **`xq81` buffer cache is a process-lifetime `static` keyed by (size, stream)** — stream-ordered and reused across the ~408 per-step GEMM calls for the stream-serialized decode path; it holds one `Buffer` per (size, stream) key (a single entry in practice: `x_tiles_pad=55`, the default stream), so the steady-state memory is one ~7.9 KB buffer (vs the per-call malloc/free churn it replaces); at process exit the buffer is not a tracked signal (the leak-fix face is unchanged — the 16-tracked/0-no-destroy line is identical to the control), so it is not a new leak.
- The **per-bucket attribution is proportional** (the ~436 ms/step delta spread over the ~408 KQLinear calls; the per-bucket measured efficiency is the follow-up — the rocprofv3 face is broken on the box, the fleet-memory finding of record).

## The checks (the gate's closing lines)

- persona grep (the 9-class persona pattern set, the standing check of record) over the full PR diff (docs + patch artifact): **0 hits**.
- the wrap detector over the full PR diff (the 37 md files of the PR): **0 hits** (the s5-1 spec's 5 hard-wrap pairs reflowed this round; the stricter variant clean on the spec).
- `uv run ruff check .`: **PASS**. `uv run ruff format --check .`: **PASS**.
- size gate (`scripts/size_ratchet.py --base HEAD`): **PASS** (no repo source file touched; the four fix files are in the vendored fork / on the box, not in this repo).
