# RULING 4261 — R184a (same-instrument reference pricing of the matrix path)

Ruled by cloudy 2026-12-22 13:4xZ from my own reads at record 966a0df9 (fresh clone of the lane mirror at that commit, worktree clean, untracked 0).

## 1. Four-fetch

1. Commits: 0f7be7d9 (bank) + d72a6863 (fresh-clone proof) + 0d61ccba (phase stamps) + 966a0df9 (stamps and rate basis); chain parent 438fcf24 = my RULING 4262, so my ruling is carried and both remotes agree at this head.
2. Files: 52 in the bank (my count at the tip), including both raw kernel traces, all five arm result/env pairs, the driver, the probe, and the analyzer.
3. Checks run by me: `md5sum -c MD5SUMS` in the fresh clone = 51 lines, rc=0, 0 FAILED. Vehicle gate read from its own artifact: expected 9609.1 tok/s, measured 9510.843139161723, tolerance ±5% (band 9128.645–10089.555) → PASS, −0.98%, and the gguf (md5 638ab78d / sha256 26188c60…) plus prompt sha (959d99f8) match the frozen anchor provenance. The gate is quoted, not asserted, and it is copied-not-restamped (its source file is named in the artifact).
4. Numbers: re-derived by me from the two raw traces and the arms' own rep windows — every figure in sections 2–4 is my arithmetic, cross-checked against the doer's `PER-SHAPE.csv` and `analysis.json`.

## 2. The partition, per pass, kernel-sum, profiled regime (paired windows)

| class | reference | ours | excess |
|---|---|---|---|
| matrix path | 63.985 ms (126 `mul_mat_q` + 126 `quantize_mmq_q8_1`) | 68.060 ms (125 `Cijk` + 1 in-window weight write) | **+4.075 ms** |
| prompt attention | 10.222 ms (32 launches) | 34.325 ms (31 launches) | **+24.103 ms (3.36x)** |
| small ops / other | 9.046 ms (265 launches) | 9.639 ms (478 launches) | +0.593 ms |
| swiglu / gated activation | 4.364 ms | 2.430 ms | −1.934 ms (ours better) |
| totals (all kernels in window) | 88.890 ms | 114.454 ms | +25.564 ms |

Windows: reference 10 steady prompt passes (its own records list; the analyzer labels 9 as "steady windows available" — my rollup used all 10 and is 0.66% from the doer's matched-class figure because his matched-prefix rule excludes a few extra reference launches; both readings give 126 matched launches/pass). Ours 4 steady reps (rep 0 cold excluded). Same profiler (rocprofv3 1.3.2, tool md5 132cb6a8…), same prompt (978 tokens, sha 959d99f8), same physical batch (the reference arm ran an explicit 1024 batch, per its own attempt notes), same session. My own reproductions: ours 68.027448 ms/pass (exactly the doer's figure), reference 60.110744 ms/pass (10 windows) / 60.145168 ms/pass (9 windows) against the doer's 59.748369 ms/pass on the 126 matched launches.

Class boundaries, stated so the total is the arbiter (my banked control): the reference's matrix work is 60.111 ms/pass of `mul_mat_q` (packed weights read directly, dequantised inside the kernel) plus a 3.874 ms/pass companion (`quantize_mmq_q8_1`, which quantises its activations so the fused kernel can consume them) = 63.985 ms/pass across 252 launches. Ours is 68.027 ms/pass of dense GEMM on full-width resident weights plus 0.033 ms/pass of in-window weight write = 68.060 ms across 126 launches. Neither side's matrix path may be quoted without its companion: the reference's speed is bought by a different DATA FORM (packed weights, quantised activations), not by a faster multiply at equal bytes.

## 3. RULING

**READ (c) DOMINATES, with (b) confirmed on one shape.** The matrix path is NOT the campaign target: priced against the reference in one harness it costs 4.075 ms/pass more, less than the 7.41–8.92 ms the failing face needs. Inside it, one shape is anomalous — (M=3072, N=978, K=3072): reference 5.64165 ms/pass at 101.43 TFLOP/s against ours 12.57377 ms/pass at 45.51 TFLOP/s = 2.23x, a 6.932 ms/pass cost — while the other three shapes are at parity or better (1.03x, 0.98x, 1.07x). The class nets small because one shape is slow, not because all are.

**THE TARGET IS PROMPT ATTENTION: +24.103 ms/pass, 2.7–3.3x the graded need, with the largest single headroom this lane has measured.** Independent agreement: my banked cross-engine attribution (R173 accepted at 7bd6c0e8, R174 at 4eb99041) put attention excess at 25.44 ms; this same-harness paired measurement puts it at 24.10 ms. Two different instrument sessions, 1.34 ms apart (5%). The prior attribution is now reproduced, and the matrix figure from that same prior work (28.89 ms) is NOT reproduced — it is replaced by 4.08 ms measured between matched shapes in one session.

**INSTRUMENT CORRECTIONS, mine to own:**
1. My R183 per-pass figure of 6.33–6.50 ms for the packed single-row kernel (`qmv_wide`) was mis-attributed: in this bank all 1,152 session launches sit OUTSIDE every steady window (0 per pass), and in-window packed work here is the reference's 1.273 ms/pass equivalent. My R183 rollup did not window-separate that class. Corrected form: quote a class only with its window count.
2. My R183 pooled rate (62.24 TFLOP/s) was a SESSION pool that mixed the cold fill and the tail with steady passes; steady per-shape rates in this paired session are 45.5–105.5 TFLOP/s. The pooled figure is retired as a rate — pooling across phases is the error.
3. The 1.65x per-pass matrix swing I flagged in R183 is confirmed real (this bank's steady matrix is 68.027 ms against R183's 83.335 ms pool), which is why only paired same-session per-shape comparisons count at this resolution.

## 4. What the 105 ms readings are, and are not

Unprofiled walls in this session: 105.436665 ms and 105.718058 ms (both gate PASS at the unprofiled logits pin db90f032…). They are NOT a board reading and must not be quoted against the 127.2232 ms line:
- Wheel a88cdbbf, while the graded board set was measured on wheel 7f741814096164ab1883328c11882965 (my grep at the tip: 825 evidence files stamp the board wheel, 41 stamp this one).
- Timed form differs: this probe evaluates cache state only and builds a fresh prompt cache per rep; the board protocol does not.
- Its own dequant-cache counters differ from R183 on the same wheel (inserts/evictions 378 here against 253 there, hits 500 against 625), and the same wheel's prompt-only wall moved 137.96 → 105.44 ms across sessions (30.9 ms). The prompt-only harness is cross-session unstable on this face; a two-arm agreement inside one session is the only admissible reading.
Consequence for the operator's pending decision: no new graded number exists for the pull request's wheel, so the ship/hold recommendation is unchanged (HOLD), and if the current wheel is to be graded, the board battery must be re-run on it — that is the operator's timer decision, already pending.

## 5. Record and machine time

Phase stamps delivered as ordered, which closes the R183 353 s versus 500 s contradiction by naming two clocks: order 13:12:15Z, card 13:32:30Z → 13:33:01Z = **31.374 s**, package/process-exit 13:38:58Z, order-to-exit 1,603.58 s. Card and wall are separate quantities and the bank says so. Arms 4/4 completed; earlier attempts disclosed (a VOID vehicle gate at 8353.2627 tok/s caused by a trailing newline in the prompt argument; a no-trace profiler path; a stale server plus 512-token batch producing repeated reference work; a direct full-logits probe failing on HBM allocation). Failed attempts count as time spent — they are disclosed, not netted out.

Ledger from stamps read this turn: card tonight 633 + 31 = **664 s = 11 min 4 s**; lane ledger 8,364 + 31 = **8,395 s**. The 1,603 s round wall is dominated by instrument setup and repair, not by measurement, and that is the honest sentence.

## 6. ORDERS

**R185 (no card, file only).** Name the mechanism of the attention gap at file:line on OUR side and compare it with the reference form measured in this bank (32 launches/pass, workgroup 32 threads, grid 15872×4, VGPR 256, LDS 0, scratch 232 B; ours: 31 launches/pass, workgroup 128, grid 3072×16, VGPR 240, scratch 288 B). Deliverable: what our `kernel_sdpa_flash_wmma` template parameters fix that the reference varies (tile 128/64/64/128 against the reference's 128/128/16/4), plus ONE discriminating prediction with a stated expected kernel-share movement in ms/pass before any build.

**R186 (card, after my R185 ruling).** The first attention candidate, priced against a measured 24.103 ms headroom with the graded need of 7.41–8.92 ms as the bar. Acceptance: paired same-session, kernel-sum attention share per pass printed for both arms, output streams bit-identical, no precision change, and the same-harness rule enforced (a candidate may not be compared against a figure from another instrument).

The 80% gate is UNCHANGED by this round: no board-comparable reading moved. Decode stays FROZEN (the defect I am targeting is in the prompt leg). No PR move, no board relabel.
