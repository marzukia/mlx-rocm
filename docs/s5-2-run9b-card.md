# S5-2 run 9b — card: the quantized-gather restructure fix leg (GATE 2 landed; all gates PASS)

**Verdict: the restructure WORKS and is bit-lossless — the Q2_K file-vecdot decode GEMM drops from the 1574 ms/step vehicle class to 1138-1142 ms/step (a 27.7% step-wall cut, +38% tok/s), the md5 is bit-identical at 16/64/128 tokens on both arms (first100 + full at 128), the win is at matched clock (peak sclk 3373 vs 3365 MHz, 0.24% apart), and the run-7 leak fix holds unchanged (the clean exit prints the identical `destroyed 16 tracked run-515 no-destroy streams` on every leg, 0 no-destroy). The pre-registered expectation (~1100-1250 ms/step) is met at its strong end (1138-1142). All three named causes were addressed in one restructure leg: (1) the dequant chain restructured to extract from a CTA-wide double-buffered LDS copy instead of the per-lane serial global re-reads, (2) the 84B block loaded cooperatively (42 x 4B, 21x fewer load instructions than the 128-lane x 4B) and double-buffered (one `__syncthreads` per k) with the per-CTA dynamic shared cut from ~27.7 KB to ~3.1 KB and the Q2_K fallback J=16 occupancy re-derived 2 -> 4 CTAs, (3) the per-call `xq81` hipMalloc hoisted to a persistent (size, stream) buffer cache. The bit-identity held because the LDS copy stages TWO contiguous 84-byte blocks (168 B) — the original's code-byte reads can extend past byte 83 into the next block (cbb==64, h==2/3 reach byte 95), so staging both blocks makes the copy byte-identical to the global the original reads. All three gates PASS.**

## The gates, on the matched-clock data (session 2026-11-29 02:37Z – 03:33Z, one flock-held holder, box clean pre/inter/post; the 5 s sampler on the rocm-smi sclk face, the pp_dpm_sclk sysfs face was empty/protected this session)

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

## The scope items, landed

- **The restructure (leg 1 + 2)** — step 1 (`docs/s5-2-run9b-step1-fix-ab.md`): the `ggml_cuda_mmq_vec_dot_q2_K_file` restructure (the 84B block + the next block staged into a CTA-wide double-buffered LDS `sblk[2][176]`, loaded cooperatively with 42 x 4B loads — 21x fewer load instructions than the 128-lane x 4B serial re-reads — and double-buffered with one `__syncthreads` per k; the dequant extracts from LDS with one 8B read split into b4a/b4b; the per-CTA dynamic shared cut to `mmq_get_nbytes_shared_file` = ids + y-tile = 3136 B, dropping the ~25 KB unused x-sram for the file path; the Q2_K fallback J=16 occupancy 2 -> 4) + the `xq81` hoist (leg 3).
- **The bit-identity argument** — the LDS copy is a byte-identical copy of the 168 contiguous global bytes the original reads (in-bounds bytes 0-83 + the out-of-bounds bytes 84-95 it reaches into the next block), so every operand the dequant consumes is identical; the dequant arithmetic (same operation order, same operands) and the y-side / sum accumulation are unchanged.

## The gates passed (the card's closing line)

- **gate (a) BIT-IDENTITY** — md5 bit-identical 16/64/128, both arms, first100 + full at 128: `3848086972…` / `387b252b248fb4bbdc449ab0344204bb` / `23558e8ff3bebe180903f8553af85494`. **PASS.**
- **gate (b) STEP-WALL (the pre-registered ~1100-1250 face)** — the fix arm's p50 = 1142.4 / 1140.1 / 1138.4 ms (M16 / M64 / M128), a 27.7% cut, in the pre-registered band at its strong end. **PASS.**
- **gate (c) MATCHED-CLOCK + LEAK** — peak sclk 3373 vs 3365 MHz (0.24%); the clean exit prints the identical `destroyed 16 tracked run-515 no-destroy streams` on every leg (0 no-destroy) — the run-7 leak fix holds, the `xq81` cache introduces no new tracked-stream leak. **PASS.**
- **parity (the 05:13Z op ruling)** — the token path is untouched (bit-identical); the measured decode metric is not regressed (it is the fix target). **PASS.**

## Residues (banked, not gate-blocking)

- The **pp_dpm_sclk / pp_dpm_mclk sysfs face was empty/protected this session** (the 4096-byte file returned no content; the root-owned face); the in-run clock state was framed at the rocm-smi `sclk clock level` + `busy` face on every leg (the matched-clock gate closed on the peak-sclk 3373 vs 3365 MHz comparison + the decode-phase sclk ~3284-3336 MHz on both arms).
- The **`xq81` buffer cache is a process-lifetime `static` keyed by (size, stream)** — stream-ordered and reused across the ~408 per-step GEMM calls for the stream-serialized decode path; it holds one `Buffer` per (size, stream) key (a single entry in practice: `x_tiles_pad=55`, the default stream), so the steady-state memory is one ~7.9 KB buffer (vs the per-call malloc/free churn it replaces); at process exit the buffer is not a tracked signal (the leak-fix face is unchanged — the 16-tracked/0-no-destroy line is identical to the control), so it is not a new leak.
- The **per-bucket attribution is proportional** (the ~436 ms/step delta spread over the ~408 KQLinear calls; the per-bucket measured efficiency is the follow-up — the rocprofv3 face is broken on the box, the fleet-memory finding of record).

## The checks (the gate's closing lines)

- persona grep (the 9-class persona pattern set, the standing check of record) over the 3 new files: **0 hits**.
- the wrap detector over the 3 new files: **0 hits**.
- `uv run ruff check .`: **PASS** (the new files are docs + a patch artifact; the patch is a data file, lint-exempt class).
- size gate (`scripts/size_ratchet.py --base HEAD`): **PASS** (no repo source file touched; the four fix files are in the vendored fork / on the box, not in this repo).
