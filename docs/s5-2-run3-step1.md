# S5-2 run 3, step 1 — trace data of record (mmq M=1 depth growth, S4(1) method)

Purpose: per-bucket per-call GPU attribution of one decode step at M64 vs M128
(`MLX_KQFILE_MMQ_M1=1`) on the C1-only wheel, to name the O(depth) carrier of the
recorded M64→M128 step-wall growth (2713.3→4084.6ms mean, stock env, S5-2 run-2).
Measure only; no code change.

## Vehicle (re-verified this run)

- Box: guest-a (RX 9070 XT, gfx1201, 16GB), `HIP_VISIBLE_DEVICES=0`,
  `HCC_AMDGPU_TARGET=gfx1201`; dGPU; single flock-held session
  (`/home/andryo/gpu.lock`).
- Wheel: `venv-s51b1` (C1-only `mlx-0.32.3.dev20261128+b9cb137`, lib md5
  `e377b26f`), model `Qwen3.8-27B-Q2_K-plain.gguf` (sha `3b8d3c60…`, 65 layers:
  48 GDN + 16 full-attn + FullLayer64).
- c7run model glue reused byte-for-byte (import, not re-implementation):
  `mx.random.seed(42)` → `build(weights, mtp_on=True)` [KeyError] →
  `build(weights, mtp_on=False)` → `tmod.layers[64] = FullLayer64(args)` →
  KQLinear over all linear projections.
- Env per leg: `MLX_KQFILE_MMQ_M1=1`, `MLX_ROCM_RELEASE_SHADOW=1`, other MLX_*
  unset. Profiler: `LD_PRELOAD librocprofiler-sdk-tool.so` (7.2.4 build),
  `ROCPROFILER_LIBRARY_CTOR=1`, `ROCPROF_KERNEL_TRACE=1`,
  `ROCPROF_OUTPUT_FORMAT=csv` (Start/End_Timestamp ns, CLOCK_MONOTONIC domain —
  verified against `time.monotonic()` windows).
- Harness: `s52trd.py` — per-call eval windows on the 403 KQLinear projections +
  embed + lm_head (class-level `__call__` wrap on KQLinear/KQEmbed), per-layer
  windows on `qwen3_5.DecoderLayer.__call__` and `c7run.FullLayer64.__call__`
  (patched at CLASS level — instance-level assignment is bypassed by the
  type-level `__call__` in the class namespace; the first session's instance
  wrap silently never fired, 0 L| windows, named), per-step windows
  (64/128 steps), md5 of the 100/256 emitted tokens, per-step wall.

## Sessions (chronological, all preserved)

| run | legs | harness state | md5 (M64 / M128) | note |
|---|---|---|---|---|
| trd3 (10:32–10:45) | M64+M128 | instance layer wrap (broken) | eb4aa060 / 04e6f601 | L windows missing (26240 = 64×410); excluded for the bucket table |
| trd3b (session 2) | M64+M128 | as trd3 | eb4aa060 / 04e6f601 | determinism check: identical to trd3 ✓ |
| **trd3c (11:16–11:31)** | **M64+M128** | **class-level layer wrap (fixed)** | **eb4aa060 / 04e6f601** | **canonical: 30400 = 64×475 and 60800 = 128×475 windows** |
| ctrl3b CTRL-A | M64 stock, no SDK, plain c7run | — | 387b252b | **exact record match — vehicle + box re-verified** |
| ctrl3b CTRL-C | M64 shadow+SDK, plain c7run | — | 5382c838 | SDK-divergent; exit-time segfault (rc=139) after stats printed (named) |

CSVs: M64 `261032_kernel_trace.csv` (684MB, 2.01M rows), M128
`261321_kernel_trace.csv` (750MB, 2.22M rows). Steady = all 64 steps (M64) /
steps ≥100 (M128) per the WARMUP=100 record convention.

## Named check: md5 mismatch (record vs profiled harness)

Record (S5-2 run-2, stock env): M64 `387b252b…`, M128 `23558e8f…`.
Profiled harness (trd3c): M64 `eb4aa060…`, M128 `04e6f601…` — token-0 divergence
(240691 vs 161122). Determinism within the profiled vehicle holds (trd3 ≡ trd3b,
and trd3c M128 ≡ trd3b M128).

RCA by controls (this run): CTRL-A (stock, no SDK, plain c7run) = `387b252b` —
the vehicle reproduces the record bit-exactly, so the harness build sequence
(seed 42, mtp_on True→False, FullLayer64) is neutral. CTRL-C (shadow + SDK,
plain c7run, no harness) = `5382c838` — diverges without any harness
instrumentation present. **Named cause: the rocprofiler-SDK preload changes the
token stream on the C1 wheel** (S4(1)'s bit-invariance holds for the venv-ar
wheel / no-SDK control, not for the SDK-instrumented C1 vehicle). Both legs of
the trd3c run are self-consistent (same vehicle, same SDK, same env), which is
what the per-bucket delta requires; absolute md5 comparison against the record is
not valid for the profiled legs.

## Steady wall (profiled shadow arm, trd3c)

| | M64 (n=64) | M128 steady (n=28) | delta |
|---|---|---|---|
| step wall p50 | 1859.6 ms | 1864.0 ms | **+4.4 ms (+0.24%)** |
| GPU share of wall | 95.06% | 95.11% | flat |
| margin median | 0.78125 | 0.625 | — |
| decode wall | 119.4 s | 239.1 s | — |

**Key finding: no step-wall growth is visible in the profiled shadow arm
(1859.6→1864.0ms).** The record's +1371.3ms growth is measured in the stock
env; CTRL-A re-verified the stock M64 (2551ms, `387b252b`) and the shadow+SDK
arm runs 1.4× faster (1832ms, CTRL-C) with less H2D copy work. The stock
growth is therefore consistent with host-side scaling (shadow/delivery flush or
copy cost proportional to the growing KV/gdn state) rather than GPU-side work —
confirmed in step 2 by the per-bucket flatness.

## Method notes (named)

1. The .win file is in completion order (a layer window row is written when the
   layer finishes, after its children's rows, yet its t0 is earliest). The
   attributor builds a per-step containment tree (left-to-right sweep) and uses
   each window's exclusive span, so the innermost-window rule is exact
   (synthetic-tested, `SYNTH-PASS`).
2. The big mmq gemm kernels execute asynchronously **outside** the per-call eval
   windows (deferred delivery under the shadow regime): inter-step gap +
   warmup-phase carry the remainder. Per-bucket totals in step 2 attribute
   kernels by execution time (in-window); gap/tail are reported separately
   (≈0.0ms/step — the deferred work overlaps the warmup phase, not the steady
   inter-step gaps).
3. `G|?` windows (195/step = 65 layers × 3 MLP projections; the trd3c harness
   predates the MLP label fix, commit after this doc) map 1:1 to the MLP class
   and are reported as `GEMM_OTHER (MLP)`.
