# S5-2 run 6 — card: the 5-task GPU leg (bandwidth floor, clock state, base-GEMM efficiency, tail-segfault RCA, B3 A/B)

**Verdict: all five tasks landed. (1) The local bandwidth floor is measured (READ 584 GB/s boost-class / ~359 GB/s in-run at mclk 772, D2D 422, H2D 22.7, D2H 17.1 GB/s). (2) The per-step decode clock state is measured via SYSFS (sclk ~3300 MHz level-1, mclk 772 MHz level-2, dcefclk 219 MHz level-1, busy ~100; 1968 ms/step p50, 0.495 t/s). (3) The base-GEMM efficiency is DERIVED (not measured) — ~0.8–2.7% at the in-run read floor, i.e. the KQLinear quantized-gather GEMM runs ~40–120× the pure streaming minimum. (4) The tail-segfault (rc=139) is attributed to the RELEASE PATH / BOX-STATE, not the build — the open build-vs-box-state item from run 5b RESOLVES: the identical release path (ON) crashes on the older control lib (env=1) exactly as on the fix build (default-on), and the same control lib completes when the path is OFF. (5) The B3 wheel (`e3ba4145`) is BROKEN — it fails the WIP-SMOKE gate 2/2 in two different memory-safety modes (a C heap double-free → SIGABRT, and a C++ SmallVector out-of-range → Python IndexError), both at the prefill; the venv-ar control passes. The 9B vehicle is the 27B Q2_K weights throughout.**

## Task 1 — the local bandwidth floor (step 1, `s52r6-bwbench.py`)

The in-session (the record) floor, measured on the dGPU (card0, gfx1201, the 16 GB dGPU) with the `a * 2.0` D2D-copy proxy (no `.copy()` on this build): **D2D 421.66, READ 584.17, H2D 22.74, D2H 17.06 GB/s**. The standalone (cold) run: D2D 573.65, READ 579.40, H2D 22.21, D2H 17.39 GB/s. READ is the consistent metric across runs (579/584); D2D is clock/warm-sensitive (573/422). The 631.8 GB/s figure is from a different box-userland and is NOT used as a % basis here. READ (584 boost / ~359 in-run) is the weight-streaming proxy for the base GEMM (a M=1 GEMM is read-dominated).

## Task 2 — the per-step clock state (step 2, SYSFS `pp_dpm_sclk`, 32-token leg, 15 s sampling)

During decode: **sclk ~3300 MHz (level-1, dynamic 2663–3333), mclk 772 MHz (level-2), dcefclk 219 MHz (level-1, the ceiling), busy ~100.** Per-step decode: 1968 ms/step (p50), 0.495 t/s, 64.7 s/32 tokens; the 4096-token prefill is 200.4 s. `rocm-smi` exposes `dcefclk` (219 MHz), NOT `sclk` — the named gap (the sclk is only in SYSFS `pp_dpm_sclk`).

## Task 3 — the base-GEMM efficiency (step 3, DERIVED)

Per-bucket weight bytes from the model-load census (the `mx.load` dict, exact, matching the run-3 kernel classes): GEMM_OTHER 5.70286 GB (195 = 65×3), GDN_GEMM 1.81666 GB (144 = 48×3), ATTN_GEMM 0.58491 GB (68 = 17×4), LMHEAD 0.41718 GB (1); total 8.9744 GB / 866 tensors. Efficiency `= (weight_bytes / READ_inrun) / measured_ms` at the in-run read floor (~359 GB/s at mclk 772): **GEMM_OTHER 1.62%, GDN_GEMM 0.83%, ATTN_GEMM 1.17%, LMHEAD 2.68%** (boost-584 basis: 1.00/0.52/0.73/1.72%). The % is **DERIVED, not measured** — it is the ratio of the (mclk-scaled) read floor to the run-3 measured per-bucket time, and it is low because the KQLinear GEMM is a quantized *gather* (effective read ~3–9.6 GB/s, ~two orders below the pure streaming floor), not a pure contiguous streaming read.

## Task 4 — the tail-segfault RCA (step 4, the open item from run 5b): BOX-STATE, resolved

| leg | lib (md5) | release path | ends at | rc |
|---|---|---|---|---|
| SMOKE-AR / B3B (control) | venv-ar `cdb74a5794…` | OFF (env unset) | DONE-STATS (clean) | **0** |
| RCA-A (fix build) | venv-r5b `461473a3…` | ON (default) | after MD5, artifact-tail `np.save` | **139** |
| RCA-B (control lib) | venv-ar `cdb74a5794…` | ON (env=1) | after MD5, artifact-tail `np.save` | **139** |

The release path (ON) completes the full token leg with a **bit-identical md5** (`3848086972…`) then segfaults (rc=139) in the post-decode artifact tail, **on both builds** — the fix build (default-on) and the older control build (env=1). The same control build completes when the path is OFF. **Verdict: BOX-STATE (the release path on this box-userland), not build-specific; the "fix" (making the path the default) does not prevent the crash.** The open build-vs-box-state attribution from run 5b resolves to the release path / box-state. Caveat: the two libs are built at different times (the 11-28 2.7-min fix build vs the 11-27 control build), so "the same source path" is the `g_release_shadow`-gated code path, not a byte-identical lib — but the older control build reproducing the exact rc=139 rules out the fix build's compilation as the cause.

## Task 5 — the B3 A/B verdict (step 5): the B3 wheel is BROKEN

| leg | venv (lib) | arm | ends at | md5 | rc |
|---|---|---|---|---|---|
| SMOKE-B3 / B3A-B3 | venv-b3 `e3ba4145…` | B3 | `free(): invalid pointer` (heap abort) after BUILD-OK | — | **134** |
| B3A-RETEST | venv-b3 `e3ba4145…` | B3 (clean re-run) | `IndexError: SmallVector out of range` at `mx.eval(lr)` (line 215) | — | **1** |
| B3B-AR | venv-ar `cdb74a5794…` | control | DONE-STATS (clean) | `3848086972…` (bit-identical) | **0** |

**The B3 wheel (`e3ba4145`) is broken** — it fails the WIP-SMOKE gate 2/2 (no MD5 reached), in two different memory-safety modes (a C heap double-free → SIGABRT, and a C++ SmallVector out-of-range → Python IndexError), both at the prefill (`mx.eval(lr)`). The control (venv-ar) passes. The non-determinism of the two failure modes is the signature of a latent memory-safety bug whose manifestation depends on the run's memory layout. **Do not ship `e3ba4145`.** The prefill crash here is a *different* failure from the run-5b/rc=139 artifact-tail class (step 4).

## Process + residues

- Per-step commits EARLY (step 1 at 347375b, step 2 at 35ba70e, step 3/4/5 + card this commit) — the t3629 zero-commit process finding held.
- WIP-SMOKE gate held at the top (16-token decode-start smoke: SMOKE-AR PASS md5 `3848086972…`; SMOKE-R5B decode-start PASS then rc=139 at the artifact tail; SMOKE-B3 FAIL — the B3 arm's gate-fail is the task-5 finding).
- No hostprobe for the RUN-6 legs (the clean path — isolates build vs box-state without the interposer variable).
- `SharedSignalPool … N Signals leaked` = the named RUN-7 leak class (non-fatal, on the record in every leg).
- The MTP-ON LOAD-FAULT (shared-head design) → MTP-OFF fallback is expected (same as every leg).
- The GGUF metadata reader was abandoned (the non-standard array format — count read as 4294967304, only 16/51 keys) in favor of the model-load census (the exact per-bucket weight bytes). The 631.8 GB/s floor is from a different box-userland and is NOT used as a % basis.
- Clock state of record: the dGPU sclk is only in SYSFS `pp_dpm_sclk` (`rocm-smi` exposes `dcefclk`, not `sclk` — the named gap); the efficiency % is framed at the measured in-run decode clock (mclk 772, sclk level-1 ~3300, dcefclk 219), not at the boost-class floor.
