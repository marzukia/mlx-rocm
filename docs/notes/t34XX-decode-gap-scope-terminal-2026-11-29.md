# T34XX DECODE-GAP SCOPE (helium, card 1): TERMINAL — REPRODUCES 42.3 CLASS + PER-BUCKET PROFILE COMPLETE

2026-11-29. Box helium, leg on HSA agent 1 / rocm-smi GPU[0] (PCI 0b,
"AMD Radeon AI PRO R9700" gfx1201), serve on rocm-smi GPU[1] (PCI 0e) untouched.
Anchor: 70.21 t/s same-card llama.cpp plain-AR decode of record since the t3278 era (cited;
not re-measured this leg — mechanism asymmetry: anchor = plain AR 1 tok/step, no MTP/draft).

## 1. Verdict

- 42.3-class reproduction: **median 42.46 t/s (42.06 / 42.53 / 42.46) ≥ 40.0 ✓**, TPK 3.625,
  D1/D2/D3 = 96.9 / 86.3 / 98.1 (identical to the 3552 record), lossless 3/3 (ALLTOKS identical
  across the 3 measured rounds — the known degenerate 3331/64 pattern, same as 3552).
- Profiled round (t3316 INSTR, 4th pass): 26.84 t/s under instrumentation (18.14 s vs 11.47 s
  uninstrumented wall; the sync-boundary wrap costs ~52% wall), lossless (ALLTOKS identical).
- Per-bucket decode table delivered below (measured, host-side sync boundaries; the only
  mechanism available on this box — per-kernel GPU timing is unavailable, rocprof 1.1.0/1.3.2
  broken on record).

## 2. Box discipline

- `gpu.lock` + `serve.lock` FREE pre-leg; the leg ran under `flock` hold
  (08:07:36Z → 08:11:27Z, 4 min); lock FREE post-leg. One GPU job at a time ✓.
- Serve untouched: PIDs 425267 / 426079 alive pre and post, health 200 pre and post, 98% VRAM /
  100% use on GPU[1] throughout (unrotated).
- venv baseline AS-IS: `libmlx.so` d89fe540 / `core...so` 10c1b831 at PRE / POST-INSTR / EXIT
  (md5ledger) and in-leg vehicle check. No staged wheel, no build.
- Placement (delta j): fresh-process probe (2 GiB mx.zeros hold) lands on rocm-smi GPU[0]
  (0→7% VRAM, freed to 0) with `HIP_VISIBLE_DEVICES=1`; GPU[1] (serve) unchanged. Confirmed
  pre-leg (07:5xZ) and in-leg (08:07:38Z). The 11-27 kfd record (agent 1 = PCI 0b) holds.
- Disk / tmp: gauntlet-results 2503256510 → 2510866152 bytes (this leg's dir only); no /tmp
  leftovers from this leg (the Nov-25 `t34xx_leg.sh` is pre-existing); hostmem 23 G free pre and post.
- HBM floor probe (banked): 305.0 → 306.4 GB/s, peak 306.4 (banked class ✓).

## 3. Vehicle / driver

- Base: 3552 proven delta'd driver (md5 f97c63c880e3adbc6a0e988ccbca68e6; itself base
  t3374_restamp_4bit.sh fbe12d4f369d99ccc6a9b8b618d545bc + 3552 deltas a–f), verbatim except:
  - (g) t3316 INSTR section ARMED (restored from the banked base driver, section verbatim;
    `T3316_PROF_OUT` adapted; md5ledger POST-INSTR restored): prewarm + 1 measured round under
    the class-instrumented wrap (`t3316_wrap.py` + `t3316prof.py`), after the official section.
  - (h) results dir `BH/gauntlet-results/t34XX-decode-gap-scope` (BH = the box home root; box paths in this card are relative to it).
  - (i) smi sampler + pre/post greps sample BOTH cards labeled (`LEG-G0` = leg card GPU[0],
    `SRV-G1` = serve card GPU[1]) — 3552 sampled GPU[1], which is the serve card under the
    post-2026-11-27 kfd state. Banked 460×5 s cadence stays.
  - (j) in-leg placement probe (2 GiB hold; delta must land on LEG-G0).
- Driver md5 `aaafe192979064bef36d0751167595d1` (verified on upload). T3478 vehicle verbatim
  (all 6 file md5s checked pre-leg); venv vehicle `gauntlet-vehicle-venv` (d89fe540 baseline).
- Clock regime: AUTO, unpinned (recorded, not pinned). During official decode: sclk ramp
  41 → 2845 (median) → 3285 MHz, GPU use 98.5%, mem activity 22.5% (smi battery, both cards).

## 4. Official face (uninstrumented, the 42.3-class gate)

| round | GEN s | t/s | TPK | D1/D2/D3 % | ALLTOKS |
|---|---|---|---|---|---|
| prewarm | 2.73 (8 tok) | 2.93 | 1.000 | — | (8 tok, degenerate start) |
| 1 | 11.58 (487 tok) | 42.06 | 3.625 | 96.9/86.3/98.1 | identical (487 tok, 3331/64 pattern) |
| 2 | 11.45 | 42.53 | 3.625 | 96.9/86.3/98.1 | identical |
| 3 | 11.47 | 42.46 | 3.625 | 96.9/86.3/98.1 | identical |

Step wall (median round): 89.61 ms/step, 3.625 tok/step → 24.72 ms/tok. PEAK_MEM 20.64 GiB
(instrumented process; the official face ran the same model/config).

## 5. Per-bucket decode table (profiled round, MEASURED at host-side sync boundaries)

Per verify step (128 steps, 487 tok; instrumented wall 141.72 ms/step). Counts are op calls
(the banked mechanism's granularity; one op call ≈ 1–2 kernel launches — per-kernel launch
counts are unavailable on this box, see §6).

| bucket | ms/step (instr) | % of wall | calls/step | µs/call |
|---|---|---|---|---|
| gemm (mmq Q4K, verify+draft) | 96.32 | 68.0% | 613 | 157 |
| gdntape (fused GDN tape op) | 10.88 | 7.7% | 56.6 | 192 |
| attn (sdpa + rope drain) | 6.29 | 4.4% | 21.9 | 288 |
| swiglu (mlp non-GEMM) | 6.18 | 4.4% | 78.5 | 79 |
| norm (RMSNorm) | 0.22 | 0.2% | 212 | 1.0 |
| **class sum** | **119.89** | 84.6% | | |
| host-side residual (wall − class sum) | 21.83 | 15.4% | | |

GEMM vs non-GEMM glue: 80.3% of the class sum is GEMM. The draft scope (MTP draft generation,
11.23 ms/step instr: gemm 1319.0 ms / attn 86.8 / swiglu 29.7 / norm 2.6 per 128 steps) is
inside the gemm/attn/mlp/norm rows above (draft gemm = 9.52 ms/step of the 96.32).

Repack (mmq repack unit, in-process micro-probe, MEASURED): M=3 (decode class):
first-touch 17.96 ms / repeat 0.19 ms → unit 17.77 ms; M=253: 19.13 ms. One-shot per distinct
weight (LRU-cached), paid in prewarm — NOT a per-step cost.

## 6. Host-side section (bounds, not point values)

- Host-side sync wait + launch overhead = the 15.4% residual (21.83 ms/step instr; ≈13.8 ms/step
  transferred to the official 89.61 ms timeline, DERIVED share-transfer). UPPER BOUND: it includes
  the instrumentation's own sync overhead; the uninstrumented share is lower.
- Per-call malloc / xquant: NOT measured on this vehicle (the 4-bit Q4K weights are pre-quantized
  in safetensors — no per-step xquant; the s5-2 chain's per-call xquant + hipMalloc finding is
  source-backed for the 9B Q2_K vehicle, not this one).
- Per-kernel GPU timing: unavailable (rocprof 1.1.0 and 1.3.2 write empty traces on this box, on
  record; both 1.1.0 and 1.3.2 verified-broken). The host-side wall is the mechanism.
- `[cfgq4k]`/`[launch4k]` per-launch labels (MLX_MMQ_CFG=1): all 12832 official labels are
  M=512 (prefill chunk shape) — the decode M-class GEMMs do not label on this wheel. The
  per-shape weight census comes from the M=512 labels (see §7).
- GEMM launch count per step: 613 op calls (MEASURED); kernel launches ≈ 613–1226 (derived
  range: 1 launch/call + optional repack/quant glue kernel).

## 7. Derived quantities (method labeled)

- Weight bytes/step: 1 full weight sweep per step. Per-512-chunk census from the M=512 labels
  (weight B = N·K×0.53125, Q4K layout) = 13.6 GB (4096-token prefill = 108.79 GB / 8 chunks,
  MEASURED labels → per-chunk DERIVED). GEMM weight B/step ≈ 13.6 GB (DERIVED: one sweep covers
  every distinct weight; 613 calls/step over ~220 distinct weight matrices).
- HBM floor for the sweep: 13.6 GB / 306.4 GB/s = **44.4 ms/step** (DERIVED, banked HBM floor).
- GEMM efficiency vs floor: 46% on the instrumented timeline (96.32 ms); ≈73% transferred to the
  official 89.61 ms timeline (60.9 ms) (DERIVED share-transfer).
- GEMM→HBM-floor step floor: 44.4 + 14.9 (non-GEMM classes) + 13.8 (host residual) = 73.1 ms/step
  → **≈52.0 t/s** (DERIVED; upper bound on the GEMM lever).
- Gap accounting vs 70.21: total gap 27.75 t/s. GEMM→floor closes 9.6 t/s (35% of the gap);
  the remaining 18.2 t/s sits in non-GEMM classes (14.9 ms/step: gdntape 6.9 + attn 4.0 +
  swiglu 3.9 + norm 0.1 on the official timeline) + host residual (13.8 ms/step) + the MTP
  draft mechanism cost (which the plain-AR anchor does not pay — the mechanism asymmetry).
- Per-token: us 24.72 ms/tok (89.61/3.625) vs anchor 14.24 ms/tok (1000/70.21) = 1.73×;
  weight bytes/tok: us 3.75 GB (13.6/3.625) vs anchor 13.6 GB — we read 3.6× less weight per token yet take 1.73× longer per token: the per-byte pipeline throughput is the gap, not the byte count.

## 8. Named top levers (with gap share, from §7)

1. **L1 GEMM (mmq Q4K) decode efficiency** — 68.0% of the measured wall. GEMM→HBM-floor:
   42.46 → ~52.0 t/s (closes 35% of the 27.75 t/s gap). Sub-levers: decode-M-class kernel
   config (J/I/nthreads/K_vram for M=1–4 — mechanism gap: unlabeled this leg), launch
   batching (613 launches/step), and the per-byte throughput of the Q4K dequant-dot path.
2. **L2 GDN fused tape op** — 7.7% of the wall (192 µs/call × 56.6/step), the single largest
   non-GEMM bucket; the t3381 SASS lineage (VGPR occupancy / in-flight b128) is the code-side
   route.
3. **L3 Host-side residual** — 15.4% of the wall (upper bound): launch overhead, the
   argmax/head `int()` full-sync ×3/step (MTP draft head), rope/residual glue. Bounded, not
   point-valued, until per-kernel GPU timing exists (blocked: rocprof broken on record).
4. **L4 MTP draft overhead** — 11.23 ms/step instr (~8% of the wall; gemm 9.52 + attn 0.61 +
   swiglu 0.23 + norm 0.02): 3 draft generations per step; the plain-AR anchor does not pay
   it. Lever = draft-pipeline efficiency, or a controlled plain-AR A/B inside mlx-rocm
   (removes the mechanism asymmetry from the comparison).

## 9. Artifacts / provenance

- Box: `BH/gauntlet-results/t34XX-decode-gap-scope/` — `run.sh` (aaafe192),
  `battery.log`, `battery-smi.log`, `kprof-official.log`, `kprof-instr.log`,
  `t34XX-decode-gap-scope-prof.json`, `hbm-probe.log`, `place-probe.{py,out}`.
- Leg: 08:07:36Z → 08:11:27Z (lock held then released). No staged wheels, no builds, venv baseline AS-IS (d89fe540 / 10c1b831 at every ledger point).
- Scope doc for the next speed leg: `docs/notes/t34XX-decode-gap-next-leg-scope-2026-11-29.md`.
- 70.21 anchor: of record since the t3278 era (cited via the 3552 card §6.2/§8; the t3278
  salvage on the mirror is exit-143 — the anchor number itself is the standing record).
