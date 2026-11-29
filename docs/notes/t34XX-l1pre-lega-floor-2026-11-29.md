# t34XX L1-PRE Leg A — the floor re-measurement (helium box leg), 2026-11-29

## 1. Scope

The pre-registered Leg A of the 27B helium gauntlet L1-PRE contract: re-measure the banked 306.4 GB/s HBM floor with the banked t3649 one-second micro-probe EXTENDED on the three arm axes — buffer sizes 256 MB / 1 GB / 4 GB / 16 GB / 32 GB, sequential coalesced wide-read (the GEMM streaming direction), and load state idle (probe alone) + back-to-back (30 s sustained, no gap between reps, the boost-class face) — 3 reps per arm, clock faces recorded per rep (AUTO regime, unpinned), on the lane card of helium (rocm-smi GPU[0] = PCI 0b = HSA agent 1 = HIP_VISIBLE_DEVICES=1, the box named by role). No build, no install (probe leg), standing box discipline verbatim. The question: is the banked floor REAL or a lower-bound class, before the config A/B pre-registers its face against it.

## 2. Timeline (all 2026-11-29 UTC)

- 10:44Z box access (publickey denied, the 09:2xZ-verified password route used). Pre-checks 10:52Z: both locks FREE (mtime 10:07Z / 09:09Z, flock-verified), serve card PIDs 425267/426079 (ps, root), health 200, lane card idle (VRAM 60,026,880 B, mclk 96 MHz), hostmem 23 G, /home 97%.
- 11:02Z run 1 (ABORTED): the first extended probe — 4 GB/16 GB/32 GB arms failed at allocation (mx.random.uniform's 2x f32 scratch: 16 GiB bf16 needs 34.4 GB f32 > the 31.83 GiB card; 4 GB hit a grid limit in the uniform kernel). Killed 11:15Z mid-leg; lock released by the trap.
- 11:30Z run 2 (ABORTED): after the mx.zeros fix, a format-string bug (6 placeholders, 5 args) made all 10 arm invocations exit 1. Completed empty 11:32Z; lock released by the trap.
- 11:35Z vehicle sanity: fresh-process 4 GB / 16 GB / 32 GB — whole-buffer 16/32 GB sums crash this vehicle's sum kernel ('invalid configuration argument'; a 16 GB whole-buffer sum passes in some process states and fails in others — the large-grid sum path is unstable on this vehicle). 2 GiB column-slice attempt read 119 GB/s (column slices are strided views: row stride = full width — the non-coalesced class the leg excludes; rejected). Row-slice (contiguous 2D block) probe validated: 16 GB 581 GB/s, 32 GB 585 GB/s.
- 12:06:28Z run 3 (OFFICIAL): full clean re-run, all 10 arms rc=0, completed 12:16:30Z, lock released by the trap. This is the measured record.

## 3. Vehicle + protocol

(BH = the box home root; box paths in this card are relative to it.)

Vehicle: the banked t3649 probe `BH/gauntlet-mlx-bench/h27b_hbm_probe.py` (md5 f039d7a41bd17a205a83a55843e754df, verified pre-run), run verbatim as the in-leg canary, plus the extended probe (`probe.py`, one process per size, `mx.zeros` 1x allocation, 2 GiB row-slice read units for 4/16/32 GB — the proven-safe grid class; 256 MB / 1 GB arms are single whole-buffer reads, the banked probe verbatim; read order sequential per cycle, the weight-streaming direction; the MX reduction kernel issues coalesced vectorized loads — the load width is not forceable from Python without a kernel build, venv pinned). Buffer bytes: 256 MiB / 1 GiB / 4 GiB / 16 GiB / 32e9 B (the 32 GB arm = 29.8 GiB — a 32 GiB buffer cannot fit the card's 34,208,743,424 B = 31.83 GiB total).
Protocol (standing box discipline verbatim): both locks FREE pre-check (mtime + flock), the whole leg under ONE flock hold (`trap 'flock -u 9' EXIT` after acquisition, the 7th convention), the 2 GiB placement probe before every official section (VRAM delta lands on LEG-G0 both times; G-MID 2,417,799,168 B on GPU[0], G-POST back to baseline), serve untouched + health 200 pre and post (PIDs 425267/426079 by ps), md5ledger PRE/POST/EXIT (libmlx.so d89fe540 + core 10c1b831, bit-identical all three), pre/post ledgers (lock mtimes, serve, venv, vehicle, disk 763G/32G@97% both, gauntlet-tree digest 17954c27 identical pre/post, hostmem 23 G both), clock AUTO unpinned with the faces recorded per rep, no venv change.
Clock sampling: rocm-smi CLI at a ~150 ms cadence in the background, achieved 3.83 Hz over 598 s — 100 Hz is not achievable on this box (the userland rsmi clock API is unavailable; the CLI is the only working path); the face is the window min/median/max at the achieved rate (DPM transitions are seconds-scale, so 3.83 Hz resolves the clock class).

## 4. Canaries

The banked t3649 probe (verbatim, 1 GiB, 5 reps of 40 iters): 305.1 / 305.9 / 306.4 / 306.3 / 306.4, peak 306.4 GB/s — the banked class reproduces exactly. Note on the record: the canary ran before the sampler started (its window 12:06:29→12:06:30 has no clock samples; the first sampler sample 1 s later shows the card already decayed to sclk 0 / mclk 96). Per the standing rule the canary's number is not a controlled measurement of this leg — it is a vehicle-integrity check. The 1.82x gap between the canary (306.4) and the 1 GB arm measured 30 s later (557.5, mclk 1258 throughout the window) matches the idle→boost mclk class ratio (96/772→1258) plus sclk, and is the evidence for the clock-state reading in §6.

## 5. Measured face (GB/s per size x load-state, 3 reps each, with the clock faces)

All rep windows: mclk min/med/max (MHz) and sclk med/max. The sustained arms are one continuous 90 s block per size (3 x 30 s, no gap between reps).

| arm (size x state) | reps GB/s | mclk min/med/max | sclk min/med/max |
|---|---|---|---|
| 256MB x idle | 483.4 / 482.1 / 483.1 | 1258 / 1258 / 1258 (r2 min 772) | 1281–3103 / 3255 / 3290 |
| 1GB x idle | 557.9 / 556.6 / 556.2 | 1124 / 1258 / 1258 (r2 min 875) | 1965–2848 / 3239 / 3273 |
| 4GB x idle | 580.3 / 579.6 / 579.6 | 1258 / 1258 / 1258 | 2776–3103 / 3232 / 3264 |
| 16GB x idle | 581.2 / 580.8 / 580.3 | 1258 / 1258 / 1258 | 2964–3074 / 3211 / 3266 |
| 32GB x idle | 586.8 / 585.9 / 582.3 | 96 / 1258 / 1258 (r2 edge) | 41–3152 / 3199 / 3263 |
| 256MB x sustained | 485.3 / 485.9 / 486.0 | 1258 / 1258 / 1258 all | 3147–3263 / 3265 / 3281 |
| 1GB x sustained | 557.5 / 557.4 / 557.6 | 96 / 1258 / 1258 (r1 edge) | 41–3204 / 3217 / 3269 |
| 4GB x sustained | 579.5 / 579.3 / 579.7 | 1258 / 1258 / 1258 all | 3012–3179 / 3204 / 3241 |
| 16GB x sustained | 581.0 / 581.6 / 581.7 | 1258 / 1258 / 1258 all | 168–3178 / 3201 / 3233 |
| 32GB x sustained | 586.4 / 586.7 / 586.6 | 1258 / 1258 / 1258 all | 3145–3160 / 3186 / 3213 |

Observations on the record: (a) the mclk face at the large-buffer sustained run is 1258 MHz throughout (the card's max-class mclk, = the 1258 gfx1201 max of record) — the probe IS saturating the memory controller; the idle-class 772 face did NOT recur at large-buffer sustained (it appears only as window-edge transients on a few reps, the boost ramp at window start). (b) The idle and sustained arms are within 0.5% of each other at every size: the 3 s idle reps already boost mclk to 1258 within the window on this card's DPM, so the load-state axis collapses — the measured face is the boost-class face in both states. (c) The face rises monotonically with buffer size (482 → 587) and is flat across the 4 GB → 32 GB band (580 → 587).

## 6. Decision (pre-registered faces) — NEITHER branch fired verbatim

- Branch 1 ("sustained large-buffer (>= 4 GB) >= 600 GB/s at any clock face -> the floor is the LOWER-BOUND class"): NOT met — the sustained large-buffer face is 579.3–586.7 GB/s (max 586.7 at 32 GB, at the 1258 mclk face), 97.8% of the 600 face, 2.2% short.
- Branch 2 ("306–350 GB/s at ALL sizes + load states + clock faces -> the floor is REAL"): false — the measured span is 482.1–586.8 GB/s, nowhere in 306–350.
- Data-derived (method stated, DERIVED): the banked 306.4 GB/s is the IDLE-mclk face of the same probe class — the verbatim banked probe read 306.4 at the pre-boost clock 30 s before this leg's 1 GB arm read 557.5 at the 1258 mclk face (the 1.82x gap matches the mclk class ratio plus sclk; the canary's own clock window is unsampled, §4). So the banked floor is a lower bound on the sustainable face (306.4 < 586.7, 1.92x below it) but NOT the sustainable face, and the 600 GB/s face was not met. Consequences (DERIVED, the method stated): a perfect full-sweep plain-AR kernel tops out at 586.7 / 13.6 GB = 43.1 t/s on this card (22.5 t/s against the banked face), and the 70.21 t/s reference is 1.63x the measured sustained face (955 / 586.7; the 3.1x tension against the banked floor re-derives to 1.63x against the sustained face). The L1 lever re-sizes against the 581–587 GB/s class if the A/B face pre-registers against the measured floor.
- Stance: the pre-registered labels cannot be claimed (the 600 face missed by 2.2%; the data class falls between the two branches), so the floor-class call and the target framing (whether the A/B face pre-registers against 586.7 or 306.4, and what the 70.21 reference means at 1.63x the sustained face) go to the operator (C3: the data is mine to rule; the stance is the op's call). The config A/B's face must be pre-registered against a floor after this ruling.

## 7. Box state pre/post (all gates PASS)

Pre 12:06:28Z / post 12:16:30Z: both locks FREE (flock + mtime), serve untouched (PIDs 425267/426079, health 200 both), lane VRAM 60,026,880 B → 60,141,568 B (+115 KB, baseline class), venv md5 bit-identical (d89fe540 / 10c1b831, PRE == POST == EXIT), gauntlet-tree digest identical (17954c27), vehicle md5 verified (f039d7a4), hostmem 23 G both, /home 763G/32G @97% both. No venv change (no build, no install). Lock released by the trap at 12:16:30Z.

## 8. Provenance

Box artifact dir `BH/gauntlet-results/t34XX-decode-gap-l1pre-floor-anchor/` (basename in this card): `leg.log` (the full discipline log), `clocks.log` (3.83 Hz sclk/mclk, 2,291 samples), `probe-idle.log` / `probe-sustained.log` (the 30 rep lines), `banked-canary.log` (the 306.4 reproduction), `probe.py` (the extended probe), `clock-sampler.py`, `run.sh` (the driver, the discipline verbatim), `place-probe.py` / `place-probe.out`, `nohup.out`. Banked vehicle `BH/gauntlet-mlx-bench/h27b_hbm_probe.py` (f039d7a4). Anomalies on the record: the two aborted runs (vehicle bugs, §2), the unstable large-grid sum kernel (the 2 GiB row-slice read unit), the 119 GB/s strided column-slice artifact (rejected), the 3.83 Hz sampling (100 Hz not achievable on this box), the canary's unsampled clock window, the 32 GB arm = 29.8 GiB (card capacity).

## 9. Check line

- Persona-leak: 0 hits (box named by role, box paths relative to BH, no tailnet IP / user identity / guest detail / drop-host / fleet-mail domain in tree content; git author lines exempt).
- Line-wrap: 0 hits (flowing lines, one paragraph per line).
- Format: `uv run ruff format --check` over touched files — clean (markdown not a ruff target; no code touched).
