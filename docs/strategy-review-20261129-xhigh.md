# ADVERSARIAL STRATEGY REVIEW — S5-2 Q2_K vehicle parity campaign xhigh reviewer · 2026-11-29 02:1xZ · op-ordered · zero-GPU (record + mirror reads only) Scope: docs/s5-2-run1..run9 cards on /srv/fleetwork/mlx-rocm.git + w1-journal tail + lever-finding-q2k-vehicle.md (ab-q4k-p2).

## VERDICT
 The arithmetic on the record is sound — every number I re-derived matches. The campaign is NOT chasing a side quest: the last 30h is a genuine RCA chain (each phase's output is the next phase's input). BUT the strategy has TWO load-bearing blind spots the operator's "fraction of a percent" feeling is actually pointing at:

1. **The parity reference is a cross-box number.** 41.2 t/s was measured on **neon** (ROCm 7.2.0, 11-26), not on helium (the campaign box, ROCm 10.1). The "1.53% of parity" is a cross-box, cross-userland, cross-clock, cross-depth ratio. The 41.2 oracle has **never been re-run on helium**.
2. **The in-run clock state caps a perfect kernel at 58.7–69.3% of parity.** The reference ran at boost-class streaming (631.8 GB/s class); the vehicle's in-run state is mclk 772 (359 GB/s class). If helium stays at mclk 772, no kernel work reaches parity. Whether mclk 772-in-run is normal DPM-under-low-HBM-load (the neon evidence says it is, see §3.3) or a post-window DPM fault is **unresolved on the record** — and the in-flight RUN-9b pre-registered face (1100–1250 ms = 2.0–2.2% of parity) is framed on the mclk-772 basis.
 The bug being fixed is real and measured (a serial scalar-load GEMM at 5.82 GB/s effective, 61.7x the streaming minimum; 22.1% measured dequant-ALU share; two named in-family fixable causes). It is not a confabulation. What the campaign has NOT yet fixed: the reference basis (cross-box) and the clock state (load-bearing, undiscriminated).

---

## 1. ARITHMETIC VERIFICATION (all re-derived; PASS)

| number | re-derivation | verdict |
|---|---|---|
| 0.63 tps (fixed) | 1 / 1584.9 ms = 0.6309 | exact |
| 0.366 tps (stock) | 1 / 2713.3 ms = 0.3686 | exact |
| 1.72x wall | 2713.3 / 1584.9 = 1.712 (journal's 1.72 = the 1576.4-variant: 1.7212) | class-exact, both faces on record |
| 984 → 16.1 ms = 61x | 984 / 16.1 = 61.1 | exact |
| 22.1% dequant share | 349.95 / 1580.77 = 0.22139 | exact |
| 5.82 GB/s GEMM effective | 5.70286e9 B / 0.9807 s = 5.815 | exact |
| 61.7x gap | 359 / 5.815 = 61.74 | exact |
| 0.83–2.68% per-bucket | 15.88/980.7 = 1.62 · 5.06/609.8 = 0.83 · 1.63/139.7 = 1.17 · 1.16/43.4 = 2.68 (at 359 GB/s) | all four exact |
| 1384 → 0 leak | RUN-7 card: 16-stream mechanism, post 0 / 16 / 64 / 128 | on record |
| 147x original gap | 41.2 / 0.28 = 147.1 | exact |
| in-run floor 359 | 584.17 × (772/1258) = 358.5 ≈ 359 — **mclk-linear derivation, not a measurement at 772** (labeled as derived) | honest label |
| 22.1% → ~34–37% full-removal | 22.1/0.60 = 36.8 (op-removal uncertainty 60–65%) | labeled extrapolation, valid |
| weight stream 25.00 ms (in-run) | 8.9744e9 / 359e9 = 25.00 ms | exact (this review) |
| weight stream 15.37 ms (boost-local) | 8.9744e9 / 584e9 = 15.37 ms | exact (this review) |
 Previously-caught errors on the record (verified the catches hold): the 58x division artifact (952 vs 16.4 us — RUN-5b), the dcef/mclk clock-domain misread (181/96/219 — RUN-6), the mean-vs-p50 face (+30.9% vs +28.4% — RUN-9), the wall-face ambiguity (total 1.31x vs per-step 1.72x — both on record), the 97.5% vs 104.7% card inconsistency (RUN-1). All correctly handled.

## 2. THE 41.2 PARITY REFERENCE — PROVENANCE (the load-bearing finding)

**Full provenance, from docs/lever-finding-q2k-vehicle.md (jimmy, 2026-11-26 14:0xZ, ab-q4k-p2):**

- **Engine:** llama.cpp **b12062, commit 29c720eaf, GGML_HIP + MMQ_MFMA build** (perclass-probe build dir on the box), llama-cli.
- **File:** `models/Qwen3.8-27B-Q2_K-plain.gguf`, **8,985,410,528 B, sha256 3b8d3c60…** — the SAME file as the vehicle (the RUN-4 model sha 3b8d3c60 matches). 8.985 GB at 2.5-bit = ≈28.8e9 weights = the 27B-class model. **The "9B vehicle" is a fleet ALIAS for the 27B Q2_K weights** — the RUN-6 card states it explicitly: "The 9B vehicle is the 27B Q2_K weights throughout." Naming trap for the operator, not a contradiction.
- **Invocation:** `HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 llama-cli -m models/Qwen3.8-27B-Q2_K-plain.gguf -f d500x-20261115/prompt.oneline -n 1024 --temp 0 --seed 42 -ctk q8_0 -ctv q8_0 -c 6144 -ngl 99 -t 16`. Result: prompt 54.0 t/s, **generation 41.2 t/s (24.3 ms/step), rc=0**.
- **Box (identity block, verbatim):** "**neon**, gfx1201 RX 9070 XT 16GB, ROCm 7.2.0, python 3.14, venv venv-ar." Measured 2026-11-26 (the WAVE-13 leg-2.6 era), i.e. **~36h before the 11-28 17:38Z degraded window opened, on a different box and userland than the campaign box (helium, ROCm 10.1).**
- The "631.8 GB/s" floor the campaign keeps deferring is the **neon-lane floor** — the same box as the 41.2 reference. The journal's "same card / same device" wording = same GPU *model* (RX 9070 XT 16GB), **not the same box**.

**Same-condition comparability — ruled, condition by condition:**

| axis | reference (neon 11-26) | campaign (helium 11-28/29) | comparable? |
|---|---|---|---|
| file | 3b8d3c60, 8,985,410,528 B | same sha (RUN-4) | YES |
| quantization | Q2_K plain | Q2_K (ktype-10) | YES |
| GPU | RX 9070 XT 16GB gfx1201 | same model, helium | model-YES, box-NO |
| userland | ROCm 7.2.0 | ROCm 10.1 (amdpkgs, the 10.1 swap of record) | NO |
| clock state | boost-class (631.8 GB/s streaming ≈ full HBM load) | in-run mclk 772 (359 GB/s class) | NO — this is the structural split |
| depth/context | −n 1024 generation AVERAGE, context 500→1524 (−c 6144) | M64 fixed gate | NO (matters only for the non-weight residual, see below) |
| engine | llama.cpp MMQ_MFMA | mlx file-vecdot | NO — but this is the SUBJECT of the campaign |

**Transferable:** the weight-streaming basis (8.9744 GB per step, context-independent) — valid across all rows. **Not transferable:** the non-weight residual and the clock state. The reference's 41.2 is a 1024-step average over a 500→1524 context sweep; at fixed M64 the reference's non-weight share would be *less* than its deep-context average, so using the reference residual as an upper bound at M64 is conservative (the upper bound holds — see §3).

**Verdict: the 1.53% (0.63/41.2) is a cross-box, cross-userland, cross-clock, cross-depth ratio.** It is directionally sound (the same file on the same GPU model; the box-state and clock deltas both bias the campaign number DOWN, so the true same-box gap is no worse than recorded) — but it is NOT a same-condition number, and the reference has never been re-run on helium. A helium oracle re-run (same file, same invocation: ~25 s generation + ~9 s prompt + load = a ~10-minute leg) would produce a same-box, same-userland parity reference. It is not on the record. This is the single cheapest provenance fix available.

## 3. THE CEILING COMPUTATION (mission 2)
 Reference: 41.2 t/s = 24.27 ms/token (measured, neon). Weight stream 14.23 ms at the 631.8 GB/s class (the neon floor). Non-weight residual = 24.27 − 14.23 = **10.04 ms** (a deep-context 500→1524 average; an upper bound at fixed M64 per §2).

**(a) In-run clock state (mclk 772, 359 GB/s class — the measured current state):**
- weight stream: 8.9744 GB / 359 GB/s = **25.00 ms**
- + residual upper bound 10.04 ms (no mclk scaling — the least conservative face)
- **ceiling = 35.04 ms → 28.54 t/s → 28.54/41.2 = 69.3% of parity**
- conservative face (residual mclk-scaled ×1258/772 = ×1.630 → 16.36 ms, i.e. the non-weight work also runs at 61%-clock): **41.36 ms → 24.18 t/s → 58.7% of parity**

**(b) Boost-class state (584 GB/s local measured floor, helium, 11-28):**
- weight stream: 8.9744 GB / 584 GB/s = **15.37 ms** + 10.04 ms residual
- **ceiling = 25.41 ms → 39.36 t/s → 95.5% of parity** (mixed basis: local 584 floor + neon-derived residual — labeled; the pure-neon-floor variant 14.20 + 10.04 = 24.24 ms = 100% by construction, i.e. a perfect streaming kernel at neon-boost reproduces the oracle — the reference IS the ceiling)

**Ruling: the in-run clock state is LOAD-BEARING.** At the measured current box state, a perfect streaming kernel tops out at 58.7–69.3% of parity. At boost-class state, 95.5–100%. Both the kernel fix AND the boost-class clock state are required for parity. No kernel work done while the box sits at mclk 772 can close the gap.

**Is mclk 772-in-run a degraded-state artifact or normal DPM? — unresolved on the record, but the evidence favors normal DPM-under-low-load, with one cheap discriminator available:**
- The neon identity block shows the same dGPU at mclk 772 *idle* and 96 at exit — 772 is this GPU's idle-class HBM clock on both boxes.
- The vehicle's bad kernel idles HBM (5.82 GB/s = 0.9% of the floor); the oracle streamed 631.8 GB/s (≈100% HBM load). DPM follows HBM load: bad kernel → low load → HBM downclock → the measured "in-run" state is a FEEDBACK of the kernel inefficiency, not necessarily a box defect.
- The degraded box state (release-ON rc=139 at the artifact tail; SYSFS PPT face EBUSY even at idle) is real but is scoped by the RUN-6 task-4 A/B to the **release path**, and is time-windowed (11-28 17:38Z→20:19Z per the piboy card; clean legs since via the clean-exit variant).
- **The discriminator (not yet on the record, and it is already half-built):** does mclk rise when HBM load rises on helium? The RUN-9b leg's own per-arm clock read (the S4(2) pattern, 15-s cadence, already in the protocol) answers it IN-LEG: if the fixed kernel streams at 300+ GB/s and mclk stays at 772, DPM is faulty (post-window) → the kfd/HSA reset test (piboy's lane, named on the record) is the precondition; if mclk rises to the 1258 class, the box state is not load-bearing and the ceiling moves to the §3(b) face. **The 9b terminal must read its clock read as this discriminator, not as bookkeeping.**

**Consequence for the pre-registered face:** the in-flight 9b expectation (~1100–1250 ms at full effect = 0.8–0.9 tps = 2.0–2.2% of parity) assumes the mclk-772 state persists and that the fix lands ~34% below the 1230.82 probe floor (8.9744 GB / 1.175 s = 7.64 GB/s effective — still ~47x below the 359 floor). If the DPM discriminator goes the other way, the same kernel could land far above that face (toward the 25–35 ms class = 95%+ of parity). The face is conservative on the clock axis; the clock read is what converts it into a verdict.

## 4. TIME AUDIT — the last 30h (11-28 13:00Z → 11-29 02:00Z)

| phase | wall | what it produced (the number the next phase consumed) | class |
|---|---|---|---|
| RUN-4 host RCA | ~1.5h | 976 ms/step sync-wait class (36.2% of the wall); flush/H2D REFUTED; sclk floor | **prerequisite** — named the 1.7x lever |
| RUN-5 (t3629, wall-killed) | ~4h | NO GPU data; mechanism read banked (stream 0x3e54a6b0 wait semantics) | **partially wasted** — the 4h crash-bisect/tooling burn is the real cost of the chain; the mechanism read was prerequisite |
| RUN-5b sync fix | ~2h | 984 → 16.1 ms/step (61x); 1.72x; bit-identical md5 all depths | **prerequisite** — produced the 1584.9 ms wall number |
| RUN-6 base GEMM floor | ~1.7h | local floor 584/579; in-run mclk 772; 0.83–2.68% per bucket | **prerequisite** — produced the 359/584 basis |
| RUN-7 leak fix + box scoping | ~1.2h | 1384 → 0 (16-stream mechanism); release-path scoping; the clean-exit vehicle (venv-r7) | **prerequisite-ish** — the leak fix is a no-wall-effect hygiene (side quest), but it unblocked the 9/9b vehicle and scoped the window |
| RUN-9 discriminator | ~52min | 22.1% measured dequant share (lower bound); source-banked structure; guardrail-1 verdict | **prerequisite** — produced the 9b fix shape |
| RUN-9b (in flight) | — | the fix leg | the fix |

**Verdict: a genuine RCA chain, not a side-quest chase.** Every phase's output is a measured number the next phase consumed: 976 ms → the sync fix → 16.1 ms → 1584.9 ms wall → the 359/584 basis → the 22.1% probe → the fix shape. 0.366 → 0.63 tps (1.72x) in ~13h, the remaining gap LOCALIZED (61.7x the streaming minimum, measured), the dequant share MEASURED (22.1% lower bound), two named in-family fixable causes. Real cost: the 4h t3629 burn (genuine waste) + the RUN-7 leak leg (no wall effect). Net ≈ 80–85% prerequisite.

**The blind spot the audit reveals is not time-waste — it's sequencing:** the chain fixed the host side (1.72x) and then the measurement basis, and only now reaches the GEMM kernel, while the two provenance items (§2 the cross-box reference; §3 the clock-state discriminator) were available as cheap legs the whole time and are still not on the record. The campaign is fixing the right bug, but its % of parity is being computed against a reference it could have same-boxed in a 10-minute leg and a clock state it could have discriminated with the read its own in-flight leg already takes.

## 5. CONFABULATION INTERROGATION (mandatory section)

**Verified on the record (exact):** all of §1. No bare-number violations found in the S5-2 cards' gate faces.

**Derived (labeled as such on the record — honest):** the in-run 359 floor (mclk-linear, §1); the per-bucket % (the RUN-6 card says "DERIVED (not measured)" verbatim — the best labeling on the chain); the ~34–37% dequant extrapolation.

**Flagged (confabulation-adjacent / provenance gaps — these are the real defects):**

1. **CROSS-BOX PARITY (load-bearing).** 41.2 = a neon 11-26 number; the campaign numbers = helium 11-28/29. The "1.53% of parity" and every "x% of the 41.2 parity" headline inherits this. Directionally safe (all deltas bias the campaign DOWN), not same-condition. The "same card" journal wording is a 3-word overclaim (same GPU model ≠ same box).
2. **The 14.23 ms / 630 GB/s weight-stream figure is a DIVISION, not a measurement.** 8.985e9 B / 631.8e9 B/s = 14.22 ms — the 631.7 ≈ 631.8 match is the tell. The oracle run recorded the TOTAL step (24.27 ms) and nothing below it. "The reference ran at boost-class bandwidth of 630 GB/s" is an assumption anchored on the neon-lane floor. §3's (b) face inherits it (the 95.5% is a mixed basis: local 584 floor + neon-derived residual).
3. **The "387 GB/s ≈ 60% of HBM peak" in the lever-finding card is 631.8-anchored too:** 8.985e9 / 0.02427 = 370.2 GB/s by pure file/step division; 387 ≈ 0.612 × 631.8. A 4.4% label delta, immaterial to the ceiling (which uses 24.27 ms directly) but it shows the 631.8 figure is doing arithmetic work in two places without being a helium measurement.
4. **Depth/context mismatch (bounded).** The oracle is a 1024-step average over a 500→1524 context sweep; the gate is fixed M64. The 10.04 ms residual is a deep-context average — at M64 the true reference non-weight is LOWER, so its use as an M64 upper bound is conservative. Bounded, labeled, no action.
5. **The "9B" alias.** The file is the 27B Q2_K (8.985 GB ≈ 28.8e9 weights). Every operator-facing "9B vehicle" line should carry the alias note (the RUN-6 card does; the task framing the operator is reacting to does not).
6. **mclk 772-in-run as "the measured state."** The state is measured; the 359 floor AT that state is derived (mclk-linear). And the normal-DPM-vs-fault question is open (§3.3). Labeled on the record, but the label "in-run = the measured state" slightly outruns the evidence for the floor value.
7. **No confabulation found in the gate numbers themselves** (md5 gates, rc faces, the 1384→0, the 22.1%, the 61.7x). The chain's error history (58x artifact, clock-domain misread, mean/p50 face, wall face) was all CAUGHT and CORRECTED on the record — the self-audit discipline is working.

## 6. WHAT THE CAMPAIGN IS NOT DOING (the answer to "why aren't we fixing the bug")
 The bug IS being fixed — RUN-9b (in flight) is the fix leg, with the right shape (the kqfg_mr 16B-vectorized LDS-staged double-buffered pattern, the in-tree fix shape named by RUN-9). What is missing, in cost order:

1. **A same-box parity reference (cheapest, ~10-min leg):** re-run the 41.2 oracle invocation on helium (same file sha, same build class or a current llama build — labeled). Converts every "% of parity" headline from cross-box to same-box. Do this BEFORE ruling on the 9b terminal, so the 9b number lands on a same-box basis.
2. **The DPM discriminator (already in the 9b leg):** read the 9b per-arm mclk read as the normal-DPM-vs-post-window-fault test under high HBM load (§3.3). If faulty → the kfd/HSA reset test (piboy's lane, named on the record) PRECEDES any further kernel work; if normal → the ceiling is the §3(b) face and the campaign's remaining gap is purely kernel-side.
3. **Do NOT** treat the 9b face (1100–1250 ms = 2.0–2.2% of parity) as the campaign's destination: that face is the mclk-772-basis partial-effect class, still ~47x below the in-run streaming floor. The parity-relevant question the 9b terminal must answer is whether the restructured kernel lands NEAR the 359 (or 584, if DPM is normal) GB/s effective streaming — i.e. whether GEMM_OTHER approaches 15.9 ms (in-run) / 9.8 ms (boost), not whether it approaches 980.7 − 350 ms.

**Bottom line for the operator:** the numbers you are looking at are arithmetically honest and the campaign is on the right bug — but the "% of parity" you are being quoted is computed against a reference that was measured on a different box, three days before the box state degraded, at boost-class clocks, over a 1024-step context sweep, while the vehicle number is helium, post-window, mclk-772, fixed-M64. At the measured current box state, the ceiling of a perfect kernel is 58.7–69.3% of that reference; at boost-class state, 95.5–100%. The two cheapest legs on the record (the ~10-min helium oracle re-run; the DPM read the in-flight leg already takes) convert the campaign from "a fraction of a percent of a cross-box number" to "X% of a same-box number at a discriminated clock state." That is the fix the bug-fixing campaign has been missing — not more kernel work on an undiscriminated basis.
