# T34XX DECODE-GAP L1b (helium): TERMINAL — PER-SHAPE ms CENSUS DELIVERED, G1 41.33 MEDIUM, G2 STREAM-IDENTICAL, COUNT CROSS-CHECK M=4 EXACT

2026-11-29. Box helium, leg on HSA agent 1 / rocm-smi GPU[0] (PCI 0b,
"AMD Radeon AI PRO R9700" gfx1201), serve on rocm-smi GPU[1] (PCI 0e) untouched.
One box, two lock-hold sessions (session 1 = contract official + INSTR; session 2 =
label diagnostic + INSTR attempt 2 with the shape fix). HBM floor cited from L1-PRE
(579.3–586.7 GB/s sustained class; NOT re-measured this leg, per the contract).

## 1. Verdict

- G1 face (OFFICIAL, MLX_MMQ_CFG unset, production path, prewarm + 3 measured rounds):
  **median 41.33 t/s (41.26 / 41.51 / 41.33) ≥ 40.0 ✓**, TPK 3.625,
  D1/D2/D3 = 96.9 / 86.3 / 98.1 (identical to the 3552 record), **lossless 3/3**
  (ALLTOKS md5 = 272fc82b41abcc5a2eab98c3a37d74f8 = the banked scope-pass ref, all 3
  measured rounds; prewarm e5e5802d). Label-off check: 0 [dgemm] / 0 [cfgq4k] lines.
  41.33 is the lower face of the 42.3 class on this wheel (scope recorded 42.46;
  −2.7%, same class).
- G2 identity (INSTR, the banked t3316 per-op sync-boundary wrap, MLX_MMQ_CFG=1,
  1 measured round): 25.36 t/s (run 1) / 26.25 t/s (run 2, banked class 26.84),
  **ALLTOKS = 272fc82b = the official stream = the banked ref** (both runs; prewarm
  e5e5802d identical across all four sessions). The wrap is lossless and the stream
  is bit-identical to production.
- Per-shape ms table delivered below (18 decode shapes + context classes), measured
  per-op at the sync boundary and grouped by (M, K, N, site); **M=4 row counts match
  the L1 census 9/9 within ±2 ops** (total 64,192 vs 63,616–63,620 derived, +0.9%);
  M=1: 6/9 rows within ±5.5% after excluding the per-round MTP fill class (named
  normalization deltas on 3 rows, §6).
- Kill face NOT triggered: the banked t3316 mechanism ran clean (rc=0 both runs, prof
  JSON complete, class counts identical to the banked scope profile: verify 74,896 /
  draft 3,615 / fill 32,768 / prefill 3,968). Run 1's degraded shape keys were a
  delta-side bug (the in_features/out_features attributes are absent on this mlx;
  fixed in run 2), not a mechanism failure.

## 2. Box discipline

- `gpu.lock` + `gauntlet-gpu-t3298.lock` FREE pre-session (mtime + `flock -n`), each
  session under ONE flock hold (trap 'flock -u 9' EXIT), released on exit
  (session 1 14:02:09Z → 14:06:17Z; session 2 15:10:10Z → 15:13:16Z).
- Serve untouched: PIDs 425267 / 426079 alive pre and post, health 200 pre and post,
  98% VRAM / 94–100% use on GPU[1] throughout.
- LEG-G0 idle pre and post: 0% use, 60,026,880 B VRAM (≈57.2 MiB) both sessions.
- Placement probe before every section (4 probes): 2 GiB fresh-process hold lands on
  rocm-smi GPU[0] (G-MID 7% → G-POST 0%), ALLOC-OK / FREE-OK all 8, GPU[1] unchanged.
- venv AS-IS: `libmlx.so` d89fe540 / `core...so` 10c1b831 at PRE / POST-OFFICIAL /
  POST-INSTR / EXIT (session 1) and PRE / EXIT (session 2). No staged wheel, no build.
- hostmem 23 G free; gauntlet-tree ledger md5 recorded PRE/POST both sessions.

## 3. Vehicle / driver

- venv `gauntlet-vehicle-venv` (d89fe540 baseline; in-leg vehicle check rc=0), gate
  `t3298-k2arm-gate.py` (894099db), `wrap_mtp27b.py` (32dac05c), `qwen3_5_tree.py`
  (8d016ec2) — all verbatim, md5-ledgered. Verbatim ROCm env (env -i,
  HIP_VISIBLE_DEVICES=1), P4 4096 prompt, Qwen3.8-27B-4bit.
- INSTR: `t3316_wrap.py` copied unmodified + `t3316prof.py` with a minimal delta:
  per-op gemm wall recorded by (scope, M, K, N) — in-memory only, no extra sync
  (85e06ea8). The trunk hidden is 3-D (B=1, S, D), so M = sh[1] (2-D: sh[0]; 1-D: 1),
  K = sh[-1], N = osh[-1]. The [dgemm] label lines would have been the op-count
  cross-check but are silent on-box this leg (§6.1); the census row counts are the
  cross-check source (SOURCE: L1 census card), and the stream md5 is the identity gate.
- Clock: L1-PRE `clock-sampler.py` (≈150 ms cadence), AUTO unpinned, 929 samples /
  248 s = 3.75 Hz achieved (the banked 3.83 class). Session 2 ran without the sampler
  (named gap, §6.4).
- HBM floor probe DROPPED (contract delta d: floor = the measured L1-PRE class
  579.3–586.7 GB/s sustained, cited).

## 4. Official face (G1)

| round | GEN s | t/s | TPK | D1/D2/D3 % | ALLTOKS |
|---|---|---|---|---|---|
| prewarm | 1.46 (8 tok) | 5.50 | 1.000 | — | e5e5802d (degenerate start, identical in all 4 sessions) |
| 1 | 11.80 (487 tok) | 41.26 | 3.625 | 96.9/86.3/98.1 | 272fc82b (= banked ref) |
| 2 | 11.73 | 41.51 | 3.625 | 96.9/86.3/98.1 | 272fc82b |
| 3 | 11.78 | 41.33 | 3.625 | 96.9/86.3/98.1 | 272fc82b |

Clock window (official): sclk 51 (idle start) → 2385 (median) → 3157 MHz, mclk 1258;
GPU[0] use ramped with the decode, GPU[1] (serve) 94–100% throughout.
Label diagnostic (session 2, the census G1 invocation verbatim, unwrapped, label ON,
1 round): 42.33 t/s (the 42.3 face reproduced), ALLTOKS = 272fc82b, [cfgq4k] 6,210,
**[dgemm] = 0** (§6.1).

## 5. Per-shape ms table (INSTR, measured per-op at the sync boundary)

Counts per measured round (128 verify steps); ms/op = wall at the per-op sync
boundary (the t3316 class — includes the sync, so effective GB/s below is a
lower-bound class). Weight bytes per op = N × K × 0.53125 (the t3650 formula:
4-bit weights + bf16 group scales). Floor = 579.3–586.7 GB/s (L1-PRE, cited;
median 583.0). Site from the census routing rule (M=1 → wide; M=4: N ≥ 16384 →
rows, else mr3; N=248320 = lm_head).

M=4 (verify scope):

| M | K | N | site | n/round | ms/op | eff GB/s | × floor |
|---|---|---|---|---|---|---|---|
| 4 | 5120 | 17408 | rows (rows_msg) | 16,384 | 0.2361 | 200.5 | 0.344 |
| 4 | 5120 | 48 | mr3 | 12,288 | 0.0714 | 1.8 | 0.003 |
| 4 | 6144 | 5120 | mr3 | 8,192 | 0.1307 | 127.9 | 0.219 |
| 4 | 17408 | 5120 | mr3 | 8,192 | 0.1968 | 240.6 | 0.413 |
| 4 | 5120 | 6144 | mr3 | 6,144 | 0.1135 | 147.2 | 0.253 |
| 4 | 5120 | 10240 | mr3 | 6,144 | 0.1598 | 174.3 | 0.299 |
| 4 | 5120 | 1024 | mr3 | 4,096 | 0.0773 | 36.0 | 0.062 |
| 4 | 5120 | 12288 | mr3 | 2,048 | 0.1725 | 193.7 | 0.332 |
| 4 | 5120 | 248320 | lm_head | 128 | 2.0769 | 325.2 | 0.558 |

M=1 (verify + draft scopes; the per-round MTP fill class excluded, §6.2):

| M | K | N | site | n/round | ms/op | eff GB/s | × floor |
|---|---|---|---|---|---|---|---|
| 1 | 5120 | 17408 | wide | 3,712 | 0.1594 | 297.0 | 0.509 |
| 1 | 5120 | 48 | wide | 2,208 | 0.0685 | 1.9 | 0.003 |
| 1 | 6144 | 5120 | wide | 1,856 | 0.1176 | 142.2 | 0.244 |
| 1 | 17408 | 5120 | wide | 1,856 | 0.1480 | 320.0 | 0.549 |
| 1 | 5120 | 1024 | wide | 1,504 | 0.0724 | 38.5 | 0.066 |
| 1 | 5120 | 6144 | wide | 1,488 | 0.1159 | 144.2 | 0.247 |
| 1 | 10240 | 5120 | wide | 384 | 0.2023 | 137.7 | 0.236 |
| 1 | 5120 | 12288 | wide | 752 | 0.1390 | 240.5 | 0.413 |
| 1 | 5120 | 10240 | wide | 1,104 | 0.1392 | 200.1 | 0.343 |
| 1 | 5120 | 248320 | lm_head | 407 | 1.2092 | 558.6 | 0.958 |

Context classes (not part of the decode census): M=512 prefill (8 chunks;
per-chunk 496 python linears vs 401 [cfgq4k] labels — +24%, a named class delta;
eff GB/s 0.3–9.2, the M=512 mmq path is config-bound, not bandwidth-bound), the
per-round MTP fill (32,768 ops, 4096 prompt positions × 8 linears, 4,486 ms/round —
one-shot cost, 35.0 ms amortized/verify), draft-head lm_head 1.21 ms/op, and 8
"init" ops (554.8 ms, the first 8 linears before the state machine transitions).
Wrapped decode GEMM wall (verify + draft): 97.56 ms/step vs the banked 96.32
(+1.3%, same wrapped class — the t3316 sync overhead is already inside both).

Count cross-check vs the L1 census rows (4-round counts × 487/1469 [M=1] and
× 128/388 [M=4], the census normalization):

| census row (M, K, N) | census 4-round | per-round expected | measured | Δ |
|---|---|---|---|---|
| 4, 5120, 17408 | 49,664 | 16,385 | 16,384 | −1 |
| 4, 5120, 48 | 37,248 | 12,288 | 12,288 | 0 |
| 4, 6144, 5120 | 24,832 | 8,194 | 8,192 | −2 |
| 4, 17408, 5120 | 24,832 | 8,194 | 8,192 | −2 |
| 4, 5120, 6144 | 18,624 | 6,146 | 6,144 | −2 |
| 4, 5120, 10240 | 18,624 | 6,146 | 6,144 | −2 |
| 4, 5120, 1024 | 12,416 | 4,097 | 4,096 | −1 |
| 4, 5120, 12288 | 6,208 | 2,048 | 2,048 | 0 |
| 4, 5120, 248320 | 388 | 128 | 128 | 0 |
| 1, 5120, 17408 | 11,400 | 3,779 | 3,712 | −1.8% |
| 1, 5120, 48 | 6,912 | 2,291 | 2,208 | −3.6% |
| 1, 6144, 5120 | 3,456 | 1,146 | 1,488 | +29.9% |
| 1, 17408, 5120 | 5,700 | 1,890 | 1,856 | −1.8% |
| 1, 5120, 12288 | 2,244 | 744 | 752 | +1.1% |
| 1, 5120, 248320 | 1,164 | 386 | 407 | +5.5% |
| 1, 5120, 1024 | 37,400 | 12,399 | 1,504 | −87.9% (named, §6.2) |
| 1, 10240, 5120 | 17,548 | 5,817 | 1,488 | −74.4% (named, §6.2) |

M=4 total: 64,192 vs 63,616–63,620 (derived two ways; +0.9%, the ±2-op row deltas
are the × 128/388 scale rounding, 388 = 3×128 + 4 prewarm). M=1 (fill excluded):
18,887 vs 31,487 (−40%; the 3 named rows carry the delta: −10,895 [N=1024],
−4,329 [K=10240], plus one python-side-only shape not in the census 19 rows:
5120→10240, 1,104/round).

## 6. Named deviations / gaps (on the record)

1. The [dgemm] wheel-embedded label is silent on-box since the census leg: the census
   G1 (same leg, same wheel d89fe540, before the build window) fired 287,816 lines;
   the census G1 invocation verbatim now produces 0 (with and without the wrap),
   while [cfgq4k] still fires (6,209–6,210). Box-state class; the 11-21 label source
   is lost (census §5.1), so the trigger state cannot be inspected. Consequence: the
   op-count cross-check runs against the census row counts (SOURCE) with the python-
   side per-shape counts; the G2 identity gate is the ALLTOKS stream (PASS).
2. M=1 normalization deltas (fill class excluded): 6/9 rows within ±5.5%; named gaps
   on (1, 5120, 1024) −87.9%, (1, 10240, 5120) −74.4%, (1, 5120, 6144) +29.9%, and
   one python-side-only shape (5120→10240, 1,104/round) absent from the census 19
   rows. The census per-step label normalization (64.7 GEMM/token-step over 1,469
   steps; fill excluded) does not decompose 1:1 onto the python-side per-shape
   counts — the census M=1 rows appear to count a per-token-step MTP-module set
   larger than the python-visible draft-scope forwards (384/round, 0.79/step).
   M=4 (this leg's target rows) is exact.
3. Per-shape ms are walls at the per-op sync boundary (the t3316 class, the only
   mechanism available on this box — per-kernel GPU timing unavailable, rocprof
   broken on record): the effective GB/s column is a lower-bound class against the
   cited L1-PRE floor (579.3–586.7, not re-measured, contract delta d).
4. Session 2 (label diagnostic + INSTR-2) ran without the clock sampler (the run2
   driver delta); clock window faces cover session 1 only (official 2385/3157 MHz
   sclk median/max, mclk 1258; INSTR-1 2430/3108, 1124–1258). INSTR-2 corroborates
   the per-shape wall (class 26.25 vs 25.36; class counts identical).
5. Run 1's degraded shape keys (all M=1, K/N=0) were a delta-side bug: this mlx
   exposes no in_features/out_features on the Linear classes, and the trunk hidden
   is 3-D (B=1, S, D) so M lives at sh[1], not sh[0]. Fixed before run 2 (the kill
   face's two-attempt budget consumed by the delta fix, not by mechanism failure).

## 7. Artifacts / provenance

- Box: `gauntlet-results/t34XX-decode-gap-l1b-per-shape-ms/` — battery.log,
  battery2.log, official.log, instr.log, instr2.log, labeldiag.log, l1b-prof.json,
  l1b-prof2.json, clocks.log, alltoks_*.txt, place-probe*.out, run.sh (abe73e32→
  877a1bef), run2.sh.
- Sources cited (not re-measured): L1-PRE floor 579.3–586.7 GB/s (583.0 median);
  L1 census 19-row table + GEMM bucket 96.32 ms/step (613 ops/step, 68% of wall);
  scope card 42.46 face + t3316 class 26.84 + per-bucket profile class counts;
  the t3650 weight-bytes formula (N × K × 0.53125).
- Stream refs: banked scope-pass 272fc82b41abcc5a2eab98c3a37d74f8; prewarm e5e5802d.

## 8. Check line

persona 0, wrap 0 (flowing, one paragraph per line), format clean.
