# S5-2 run 6, step 2 — the per-step clock state via SYSFS (32-token venv-ar stock leg)

Task 2 of RUN 6: the per-step clock state during a 32-token stock leg (venv-ar, the cdb74a5794 control, `MLX_ROCM_RELEASE_SHADOW` unset), sampled at 15 s cadence from the dGPU SYSFS PPT (`/sys/class/drm/card0/device/pp_dpm_sclk` / `pp_dpm_mclk`) plus `rocm-smi --showclocks` (the named gap: rocm-smi shows the `dcefclk` line, not the sclk). The leg: 4096-token prefill (200.4 s) + 32 tokens (64.7 s), no hostprobe (the clean path; the clock state is the in-run state of the stock control).

## The per-step clock state (decode phase, the last samples before the leg ends)

The leg ran at `busy≈100` throughout the compute. The per-step decode clock state (the ~2–3 SYSFS samples inside the 64.7 s decode window, before the card idles):

| signal | in-run decode value | class |
|---|---|---|
| sclk (SYSFS `pp_dpm_sclk`) | **~3300 MHz (level 1)** | the active compute clock, held at level 1 (500/≈3300/2400) |
| mclk (SYSFS `pp_dpm_mclk`) | **772 MHz (level 2)** | the HBM clock, held at level 2 (of 96/456/772/875/1124/1258) |
| dcefclk (`rocm-smi --showclocks`) | **219 MHz (level 1)** | the CE clock, at its ceiling (level 1 of 181/190/205/219) |
| `gpu_busy_percent` | **~100** | fully busy |

The `sclk` vs `dcefclk` gap is confirmed on this box-userland: SYSFS reports the compute clock at ~3300 MHz (level 1) while rocm-smi reports the CE clock at 219 MHz (level 1) — the two are different clocks (the sclk is the main compute clock, the dcefclk is the CE engine clock at its ceiling), and rocm-smi does not surface the sclk line.

## The per-step decode timing (the leg's own DONE-STATS)

`decode_wall_s=64.70` for 32 tokens → **1968 ms/step (p50, warmup-excl)**, 2643 ms/step (p95), 1560 ms/step (min), 2719 ms/step (max); `tps_all=0.495`, `eos_at=null`, `wall_exit_s=272.6`. The 4096-token prefill was 200.4 s. This is the in-run per-step baseline the base-GEMM efficiency (step 3) is framed against.

## The sclk clock-domain note (the probe vs the leg)

A ~30 s D2D probe (step 1) held the dGPU at level-1 sclk ~2663 MHz, but the 32-token leg held it at ~3300 MHz (level 1) — the sclk level-1 is a dynamic clock (it varies ~2663–3333 MHz with the workload and thermal state), and the `2400` (level 2) is a lower, fixed level. The `mclk` fluctuated 456–1258 MHz during the prefill and settled at 772 MHz (level 2) during the decode. The step-3 efficiency is framed at this in-run decode clock state (sclk level-1 ~3300 MHz, mclk 772 MHz, dcefclk 219 MHz), not at the boost-class bandwidth floor.

Run hygiene: the leg exited RC=0 (DONE-STATS present); the box was clean pre/inter/post (kfd free, VRAM 0); the 32-token MD5 is a fresh 32-token value (4451b70907) distinct from the ≤100-token reference 23558e8f (the first-100 equivalence holds only for ≤100-token legs).
