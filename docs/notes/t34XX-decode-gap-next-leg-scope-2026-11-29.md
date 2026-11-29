# T34XX DECODE-GAP — SCOPE DOC FOR THE NEXT SPEED LEG

2026-11-29. Companion to `t34XX-decode-gap-scope-terminal-2026-11-29.md`.
State of record: 42.46 t/s median (3552 class reproduced, lossless 3/3) vs the 70.21 t/s
same-card llama.cpp plain-AR anchor; gap 27.75 t/s (anchor is 66% higher).

## 1. Goal

Close the decode gap on the d89fe540 4-bit MTP vehicle. Staged:
- **G1 (the L1 leg)**: GEMM (mmq Q4K) decode efficiency — 68.0% of the measured wall;
  GEMM→HBM-floor is worth 42.46 → ~52.0 t/s (35% of the gap, DERIVED).
- **G2**: GDN tape op (7.7%) + non-GEMM classes (14.9 ms/step on the official timeline).
- **G3**: host-side residual (15.4% upper bound) — needs per-kernel GPU timing, which is
  BLOCKED on this box (rocprof 1.1.0/1.3.2 both broken on record). A toolbox/driver fix
  (or a kernel-internal event-timing alternative) is a precondition, not a side quest.
- **G4 (mechanism A/B)**: a controlled plain-AR run of the same 4-bit model inside
  mlx-rocm, removing the mechanism asymmetry (the anchor has no draft cost; the MTP
  draft overhead is 11.23 ms/step, ~8% of the wall).

## 2. What this leg established (the profile, in one paragraph)

Per verify step (3.625 tok/step, 89.61 ms wall on the official timeline; 141.72 ms on the
instrumented timeline where the buckets were measured): gemm 68.0% (613 op calls/step,
157 µs/call), gdntape 7.7% (56.6 calls, 192 µs), attn 4.4%, swiglu 4.4%, norm 0.2%,
host-side residual 15.4% (upper bound). GEMM weight sweep ≈13.6 GB/step (one full sweep;
census from the M=512 `[cfgq4k]` labels); HBM floor 306.4 GB/s → sweep floor 44.4 ms/step;
GEMM runs at ~73% of that floor on the official timeline. Repack (mmq) is one-shot per
distinct weight (17.8 ms first touch, 0.19 ms hit) — amortized in prewarm, not a per-step
cost. Per-token: 24.72 ms/tok vs the anchor's 14.24 ms/tok while reading 3.6× LESS weight
per token — the gap is per-byte pipeline throughput + glue, not byte count.

## 3. Measurement mechanism (carried forward)

1. **Banked t3316 INSTR (primary)**: per-bucket host-side sync-boundary wall + op-call
   counts + the mmq repack micro-probe. Proven this leg (42.46 official + 26.84 profiled,
   both lossless). Cost: ~52% wall on the profiled round — the buckets are measured on the
   instrumented timeline; transfer to the official timeline by share (labeled DERIVED).
2. **`[cfgq4k]`/`[launch4k]` labels (MLX_MMQ_CFG=1)**: per-launch config for GEMMs — but on
   this wheel they only label the M=512 (prefill chunk) shape. **Mechanism gap: extend the
   label site to the decode M-class (M=1–4)** so the decode GEMM kernel config
   (J/I/nthreads/K_vram) and per-shape launch census are of record. Small delta in the mmq
   cfg label site (vendor clone; re-pin in a PR when the base moves).
3. **smi battery (both cards labeled)** + HBM floor probe + clock-regime recording (AUTO,
   unpinned; record sclk class per round). Carried verbatim.
4. **Blocked**: per-kernel GPU timing (rocprof broken on record). Until fixed, the
   host-side residual stays an upper bound. Do not spend a leg "measuring" what the
   mechanism cannot measure; fix the mechanism first (G3 precondition).

## 4. Box discipline (carried verbatim)

- `gpu.lock`/`serve.lock` pre-check, leg under `flock` hold, one GPU job at a time.
- Serve (PIDs 425267/426079, port 8000) untouched, unrotated; health pre+post.
- venv baseline AS-IS (d89fe540/10c1b831); no staged wheels, no builds; md5ledger
  PRE/POST/EXIT + in-leg vehicle check.
- Placement probe (2 GiB hold → delta must land on LEG-G0 = rocm-smi GPU[0] = PCI 0b =
  HSA agent 1 = `HIP_VISIBLE_DEVICES=1`) before every official section.
- Pre/post ledgers: locks, serve, venv md5s, vehicle md5s, disk, gauntlet tree, hostmem.
- Clock regime: AUTO, unpinned (record the class; do not pin).

## 5. Leg shape (proven this leg)

Banked `t3374_restamp_4bit.sh` + 3552 deltas a–f + the 3552-delta'd driver as base
(f97c63c8) + deltas g–j (INSTR armed, results dir, both-card labeled sampler, placement
probe). Wall ≈ 4 min (HBM probe 1 s, placement probe 20 s, official prewarm+3 ≈ 2 min,
INSTR prewarm+1 ≈ 75 s). Gate: official median ≥ 40.0, lossless 3/3, D1/D2/D3 =
96.9/86.3/98.1 class, TPK 3.625 — the 42.3-class face must reproduce before any
optimization claim.

## 6. Ground rules (binding, from the strategy review R2)

- No platform/hardware blame. Levers are code-side: kernel config, launch strategy, op
  fusion, the draft pipeline. The 42.46 vs 70.21 gap is a per-byte throughput + glue gap
  on the same silicon, the same HBM (306.4 GB/s measured both ways), same clocks (AUTO).
- Every number in the next leg's card carries MEASURED / DERIVED (method) / SOURCE
  (chain). The class-sum > step-wall overlap (33%) of the instrumented timeline is a
  documented property of the sync-boundary mechanism, not a bug to "fix" in the numbers.
