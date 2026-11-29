# S5-2 oracle re-run — card: the DPM-under-high-load box leg (measure, no code change; the box-state discriminator)

**Verdict (the box-state face): the 11-26 oracle HOLDS its class under high HBM load (prompt 54.0 t/s, generation 41.4-41.5 t/s vs the 11-26 reference 41.2, within +0.5%), and the mclk face during the full prefill+decode window read 1258 MHz — the max gfx1201 memory clock — held constant across all 19 in-window samples, i.e. NOT capped by DPM. Pre-registered branch 2: the box state (the post-window DPM/mclk cap) is NOT a shared factor in the vehicle parity gap; the mclk-under-load discriminator input rules out the mclk-cap hypothesis, so the kernel streaming gap (the derived ~10.5 GB/s GEMM_OTHER effective face, the t3638 980.7-435.8 ms basis) is the whole story and the RUN-9b restructure is the whole ballgame. The 9B vehicle referenced in the lane docs = the 27B Q2_K weights (the `Qwen3.8-27B-Q2_K-plain.gguf` file below); the 9B alias is a doc-side label, not a different model. Both runs exited clean (rc=0) with the box post-state back to the idle class (no stray procs, VRAM 59,916,288 B, lock released).**

## The purpose

A box-state experiment in the S5-2 parity campaign: read the box DPM (memory clock) face under ~100% HBM streaming load to discriminate whether the box state (the post-window DPM/mclk cap) is a SHARED factor in the vehicle parity gap. The mclk-under-load read is the point of the leg. No code change, no build — the 11-26 control build is verified present at preflight. One ~2 min GPU run on the neon box (the RX 9070 XT / gfx1201 / 16 GB dGPU), run twice to recover a first-run harness parser bug on the mclk face (see residues).

## The preflight (2026-11-29 03:50Z – 03:52Z, before GPU investment; the full protocol record)

- **lock + procs** — the GPU lock free (flock-n), no stray `llama`/`hip` procs.
- **idle box face** — idle VRAM 59,916,288 B (the idle class); the rocm-smi clock face reports low-power/empty until a HIP context opens (the expected idle behavior).
- **build** — `llama-cli --version` = 0.8.0-dev (build 12062, commit 29c720eaf), the exact 11-26 class (GGML_HIP + MMQ_MFMA). Match confirmed.
- **model** — `Qwen3.8-27B-Q2_K-plain.gguf`, 8,985,410,528 B, sha256 `3b8d3c602f63414794d5f43ceb22bbb61eb586af2cddf07cbf10656860f5b80a` (re-verified at run time).
- **prompt** — `prompt.oneline`, 28,574 B / 4,096 tok, sha256 `be02c4f1a46bef08bc94d59024f9337c2406ad2dee848f807f831886424347d` (verified).
- **sampler face probe** — the `pp_dpm_mclk` / `pp_dpm_sclk` sysfs faces returned "Device or resource busy" (the protected face, the 02:37-03:33Z card residue, root-owned); the working mclk face = rocm-smi `--showclocks` "mclk clock level" (the 11-28/29 in-run sampler face, which read mclk 772); the sclk face = the sampler `sclk_dgpu` (rocm-smi `--showclocks` "sclk clock level"). The mclk-under-load read is taken from the rocm-smi face. The sampler GPU identity gate passed (card0 = 0x7550 R907XTGL, the dGPU; never the APU card1).

## The runs (the 11-26 control; the lock held for the full run, the dGPU = HIP device 0, one flock holder per run)

The invocation (the exact 11-26 control): `HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 llama-cli -m <model> -f <prompt> -n 1024 --temp 0 --seed 42 -ctk q8_0 -ctv q8_0 -c 6144 -ngl 99 -t 16` under `timeout 900`; a background sampler at 5 s interval logged timestamped sclk + mclk + VRAM across the run; full stdout captured; rc recorded.

| run | window (Z) | prompt t/s | generation t/s | mclk under load | sclk (peak → decode) | VRAM peak | rc |
|---|---|---|---|---|---|---|---|
| run 1 | 03:52:21 – 03:54:04 (~1m43s) | 54.0 | **41.5** | (not captured — the sampler face parser bug, see residues) | 3333 → 3102 MHz | 9.55 GB | 0 |
| run 2 | 04:02:04 – 04:03:47 (~1m43s) | 54.0 | **41.4** | **1258 MHz constant (all 19 in-window samples)** | 3329 → ~3117-3154 MHz | 9,558,458,368 B (~8.9 GB) | 0 |

Reference (11-26): prompt 54.0 t/s, generation 41.2 t/s, rc=0. Both runs land at prompt 54.0 and generation 41.4-41.5 — a HOLD at the 11-26 class (within +0.5%).

## The mclk-under-load read (the point of the leg)

The mclk face held **1258 MHz** — the max gfx1201 memory clock — constant across the entire prefill+decode window (run 2 samples 2-20, 04:02:09Z – 04:03:44Z), dropping to 96 MHz only in the post-run sample. The idle mclk face was 772 MHz (pre-run sample 1). Under ~100% HBM streaming load the memory clock is at its maximum and NOT throttled/capped by DPM. (The sclk face, the compute clock, peaked at 3329 MHz and drifted to the ~3117-3154 MHz class in the decode window — the expected compute-clock settle, distinct from the memory clock which stayed pinned.)

## The boxpost (both runs)

No stray `llama`/`hip` procs; VRAM back to the idle class (59,916,288 B); the lock released. Clean exit (rc=0) on both runs — the leaky-exit-poisons-the-next-proc class did not fire.

## The pre-registered interpretation (reported; the ruling is downstream)

- **Oracle generation BELOW the 41.2 t/s class** (e.g. the 25-35 t/s class) → box state (post-window + the mclk cap) is a SHARED factor → the vehicle relative parity position is better than the 1.53% same-box cross-time face → the kfd/HSA reset line (the piboy lane) + the reboot [op call] becomes load-bearing.
- **Oracle HOLDS ~41.2 t/s** → the kernel streaming gap is the WHOLE story → the RUN-9b fix is the whole ballgame.
- **This run: branch 2 (HOLD)** — generation 41.4-41.5 t/s vs 41.2 (within +0.5%), and the mclk-under-load read = 1258 MHz (the max, not capped). The two faces agree: the box state is exonerated as a shared factor; the parity gap is the vehicle-side kernel streaming (the derived ~10.5 GB/s GEMM_OTHER effective face, far below the 300+ GB/s the DPM discriminator branch needs), not a box DPM/mclk cap.

## Residues (banked, not gate-blocking)

- **run-1 mclk-face parser bug (harness, on the record)** — the run-1 sampler `face()` parsed the clock-level index ("0") rather than the Mhz value, so the mclk-under-load read was not captured on run 1 (the sclk face via `sclk_dgpu` was valid: 3333 → 3102 MHz). Run 2 corrected the parser (`grep -oE "[0-9]+Mhz"`) and captured the mclk face; the two runs are the same control class, and run 2 carries the mclk-under-load read of record. The generation face is consistent across both (41.5 / 41.4 t/s).
- **the `busy` (GPU-use) face was unreliable this session** — rocm-smi `--showuse` returned 0 across the in-window samples (the low-power warning class); the clock faces (sclk/mclk) and the VRAM face are the record, not the busy face.
- **the sysfs `pp_dpm_mclk`/`pp_dpm_sclk` faces remained "Device or resource busy"** (the protected face, root-owned; the 02:37-03:33Z card residue stands) — the rocm-smi face is the record for this leg.
- **the kfd/HSA reset is still pending** in the piboy lane (the box-state window closed at 63bce3e, release-path-scoped); the box has had no reboot since 11-26. This leg's mclk face (1258 MHz, not capped) is the discriminator input that says the pending reset is not load-bearing for the mclk-cap hypothesis.

## The checks (the closing lines)

- persona grep (the standing check of record) over the new card: the box is referenced generically (the neon box / the dGPU leg host); no box IP, no user path, no hostname in the card body. **clean.**
- the wrap detector over the new card: flowing lines, no hard-wrapped prose. **0 hits.**
- `uv run ruff check .`: PASS (docs only; no repo source touched).
- size gate (`scripts/size_ratchet.py --base HEAD`): PASS (no repo source file touched).
