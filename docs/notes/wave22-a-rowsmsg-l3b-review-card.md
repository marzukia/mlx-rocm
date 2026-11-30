# WAVE-22 REVIEWER A (CODE ANGLE, ZERO-GPU READ-ONLY): L3b rows_msg STREAMING-KERNEL TERMINAL — VERDICT: PASS (with findings F1–F6) + NEXT-LEG CALL

2026-12-01. Reviewer: wave22-A, CODE angle, zero-GPU (bare-mirror reads only; no box
engagement, no GPU, no build). Object of review: the L3b terminal @ bare-mirror head
37a04f4f (branch t34XX-decode-gap-l3-rowsmsg-streaming; GH head 2d0a8de = the same
terminal minus the card-only reflow commit — verified: 37a04f4 touches the card file
only, 12+/26- line rewrap), read in full (395 lines, self-contained). Sources read:
the L3b card; the L3 contract (368de267, fetched) + the continuation
contract (ab3f9be9, fetched); the WAVE-21 3/3 records (9f475bf
REPORT-wave21-A.md incl. the F1 CU-provenance gap; 8e6ea9e; 7be27b0); the L2 terminal
(76eff03); the A2 terminal card (fbb7483), the D2 amendment (d6993c0), the W3.1.1
series (w311b 1b38d97 / w311c ab5a333 / w311e c918f4d / w311f cb8aebe / w311g
1287a96); the in-flight L3c leg-0 card (85a6ecf); the streaming fix diff
(3e84320e..37a04f4: qmm.hip 29+/3-, qmv_rows_msg_kernel.hip 180+/4-, card); the
on-box l3-tree commits in the shared object DB (aab450b 28+/2-, 592c6b5 comment-only,
77e11ce CMakeLists.txt 531-line build-manifest + tld.cpp scratch drop); the tree
states 2add222 (L3b build base), 20cf80d (W3.1.1 G1-clean base), 9a25a92 (lane HEAD,
L3c build base), aed6a25 (repo pin) — file-blob diffs of the entire faulting kernel
family (mmq.cuh / mmq-vec-dot.cuh / mmq-load-tiles.cuh / mmq.hip / kquant_file_gemm.hip)
across all four states; the RDNA4 mmq config table + the mul_mat_q dispatch/launch
path in the 2add222 tree; docs/notes/size-ratchet.json + `scripts/size_ratchet.py
--base 3e84320e` (SIZE GATE: OK) + `uv run ruff format --check .` / `ruff check .`
(clean). The vendor tree in this worktree is the shared-object-DB worktree, so the
lane tree states are locally readable as git objects — no box engagement was needed.

## Verdict (CODE angle): PASS — with findings F1–F6 (none load-bearing; F2/F4 are the
two that matter for the next leg)

The fix-number face survives independent re-computation (−6.3% verified from the card's
own raws; all roofline fractions re-derived; the WAVE-21 F1 CU-provenance gap is CLOSED
by the card's P1 three-way on-box resolution). The row-exact claim is VERIFIED at the
source level (stream kernel vs base kernel, line-by-line) and is correctly scoped by
the in-build 4-arm bit-identity. The G1 fault forensics SUPPORT the card's
artifact-anchor ruling — and this review NARROWS it: the faulting kernel family is
different code in the faulting (2add222-class) vs the clean (20cf80d/9a25a92-class)
build states, a 275-line delta in which the card's "[t4r] prewarm tree trace" is
re-identified as an active per-block printf flood INSIDE the faulting kernel itself
(F2), with the J_MAJOR/get_i mma mapping + C-accumulator zero-init as the secondary
component. The streaming-kernel exoneration is SOUND and complete — no missing control
for the streaming code specifically (arm N + source containment + the 7/7 pre-L3b
fault record without any streaming code). The what-is-owed option (1) is the correct
next leg, and the in-flight L3c executes it on the right tree base (the 9a25a92 class,
whose mmq kernel family is byte-identical to the G1-clean W3.1.1 state) — with two
caveats the L3b card did not pre-register (F4: the W3.1.1 SLOW class makes the
pre-registered absolute K1 threshold `t/s <45` fire mechanically on a 30-class base
even if the streaming fix works; F5: the L3c build uses the lane-deviant CMakeLists
that gap 9 just root-caused — the same CL lineage W3.1.1 explored). NEXT-LEG CALL:
proceed with L3c as specified; pre-register the SLOW-class wheel-relative K1
adjudication; bank the F2 DBG_T4K owner-candidate so option (2) (the S0 root-cause)
starts from a named hypothesis if L3c's G1 fails.

## 1. THE FIX-NUMBER FACE — recomputed from the card's stated raws (VERIFIED)

- **−6.3%**: 161.2 → 151.1 us = −10.1 us; 10.1/161.2 = 6.266% → "−6.3%" ✓. Inside the
  contract's +5–10% band in magnitude (6.3 ∈ [5,10]) — but note (F6, framing): the
  contract's +5–10% band is registered on the E2E t/s face (44.6–46.7 t/s = 63.5–66.5%
  of 70.21, band internally consistent: 44.6/70.21 = 63.5%, 46.7/70.21 = 66.5%); the
  isolated face's own contract cap is 16.6% (WAVE-21 item 6: 160.6 → 133.5–133.9 us).
  The −6.3% isolated delta is well under the 16.6% cap; the "inside the contract's own
  +5–10% prediction band" phrasing borrows the e2e band for the isolated face.
- **Hoist control +3.4%**: 166.6/161.2 = 1.0335 → +3.35% → "+3.4%" ✓. The L2 hoist
  class is 162.2/166.4 vs 160.6/159.4 (WAVE-21 F5: +1.0%/+4.4% slower) — 166.6 is
  inside the L2 flat-to-negative class ✓ ("as L2 ruled" holds).
- **FMA count**: M×N×K = 4 × 17408 × 5120 = 356,515,840 = "356.5e6" ✓ (the WAVE-21
  exact figure 356,515,840 is the same).
- **Arm A 2211.6 GFMA/s**: 356,515,840/161.2e-6 = 2211.6 ✓. **Arm S 2359.4**:
  356,515,840/151.1e-6 = 2359.5 (card 2359.4, 0.005% — rounding class) ✓.
- **Theoretical roof 2990.7 GFMA/s** at the committed window (sclk 2913–2926 MHz):
  1024 FMA/clk × [2.913, 2.926] GHz = [2982.9, 2996.2] — 2990.7 ∈ window ✓ (↔ 2.92055
  GHz, an in-window average of the P2 samples; §5's 2990 ↔ 2.920 GHz — consistent).
- **73.9% / 78.9%**: 2211.6/2990.7 = 73.95% → 73.9% ✓; 2359.4/2990.7 = 78.89% →
  78.9% ✓. **+5.0pp** = 78.9 − 73.9 ✓.
- **Clock-scaled capacity 2590 GFMA/s** = 2905.7 @ 3282 MHz scaled to 2926 (window
  top): 2905.7 × 2926/3282 = 2590.5 ✓. **85.4% / 91.1%**: 2211.6/2590.5 = 85.37% ✓;
  2359.4/2590.5 = 91.08% ✓. **+5.7pp** = 91.1 − 85.4 ✓. (§5's 2583 ↔ 2917 MHz window
  bottom, 2229.5/2583 = 86.3% — internally consistent per-section; the capacity
  anchor's clock choice varies across the window between sections: 85.4–86.3% /
  91.1–91.4% — a window-spread note, not an error.)
- **Roof time**: 356.5e6/2990.7e9 = 119.2 us (§5's "roof 119.2 us" ✓). §1's
  "(2990.7 GFMA/s; roof 119.5 us)" mixes references: 119.5 us ↔ 2983 GFMA/s ↔ 2913 MHz
  (window bottom) in the same parenthetical as 2990.7 — rounding-class internal
  inconsistency (F1a).
- **WAVE-21 band reproduction**: 83.8% at 2.616 GHz (§1) vs 83.5% (§3). Recomputed:
  356.5e6/159.4e-6 = 2236.6 GFMA/s (census FACE-A) → /2679.3 (1024×2.616) = 83.48%;
  356.5e6/159.9e-6 = 2229.5 (run-3) → 83.21%. §3's 83.5% is reproducible from the
  card's own numbers; §1's 83.8% is not exactly (needs ~158.8 us or ~2.606 GHz). Both
  are inside the stated 82.2–84.2 band, so the band-reproduction claim HOLDS (F1b).
- **"At the committed 2.92 GHz window the base = 74.5% theoretical"**: 2229.5/2990 =
  74.57% → 74.5% ✓.
- **"The roof drops 15.6% faster than the wall"**: 15.6% is EXACTLY reproducible as
  the gap between the theoretical roof (1024 FMA/clk) and the measured sustained
  machine capacity (2905.7/3.282 = 885.3 FMA/clk = 86.4% of theoretical):
  1024/885.34 − 1 = 15.66% — clock-invariant across the window. As a roof-vs-wall
  rate-of-change comparison it does not reproduce (2.616→2.92: roof +11.6% vs wall
  +0.3%; 3.282→2.92: roof −11.0% vs wall +0.3%). The substance — a clock-invariant
  component (= HBM stream + overlap gap, the streaming design target) — is well
  supported by §5's own invariance data (159.1–159.9 us, ±0.4%, across the 2.6–3.3 GHz
  class; achieved 2211–2237 GFMA/s flat). The phrasing is loose (F1c); the number is
  the theoretical/capacity gap.
- **GB/s spot-check** (secondary record): 312.2 GB/s at 161.2 us ↔ ~50.3 MB traffic
  (44.56 MB weight ×1 + 2.79 MB scales + 2.79 MB biases + x/out) — consistent with
  the WAVE-21 F6 byte-accounting; arm S 332.9 GB/s ↔ the same byte set at 151.1 us ✓.
- **d89 control attribution**: "42.16 t/s … 60.4% of the 70.21 anchor" — 42.16/70.21
  = 60.05%; 60.4% = the banked 42.41 class (42.41/70.21 = 60.40%). The card's own §3
  assigns the 42.18–42.27 same-day faces "60.0–60.2%". 42.16 is 0.25 t/s below the
  42.41–42.45 class floor but inside the same-day measured span (42.18–42.27); the
  class attribution is a touch generous (F1d, minor).

**Finding F1 (minor, rounding/wording class, none load-bearing)**: (a) §1 "roof 119.5
us" vs 2990.7 in the same parenthetical (119.2 is the consistent value); (b) §1 "83.8%
at 2.616" vs §3 "83.5%" (recomputed 83.2–83.5); (c) "the roof drops 15.6% faster than
the wall" — 15.66% reproduces as the theoretical-vs-measured-capacity gap, not as a
roof-vs-wall rate-of-change; (d) 42.16 ↔ "60.4% of the anchor" (60.0%). All inside
their stated windows/bands; the verdict-grade numbers (−6.3%, 73.9/78.9%, 85.4/91.1%,
74.5%, band reproduction) are exact.

## 2. THE FMA-ROOFLINE YARDSTICK + THE CU-COUNT SOURCE (WAVE-21 F1 GAP — CLOSED)

- **The formula 1024 FMA/clk = 32 CU × 16 × 2**: 32 CU × 32 FMA/clk/CU. The "16 × 2"
  is the one-32-wide-FMA3-per-CU-per-clock RDNA4 spec decomposed as 2×16 lanes — the
  same "1 FMA3/CU" premise WAVE-21 A's report used (11,141,120 wave-FMA-instructions
  / (32 CU × 1 FMA3/clk × sclk) = 133.9 us @ 2.6 GHz; the two forms are algebraically
  identical: 356,515,840 lane-FMA / 1024 FMA/clk / 2.608 GHz = 133.5 us ✓).
- **The CU-count source (F1 of WAVE-21, which found the 32-CU figure cited without a
  named source — guest-a SKU records only, a different physical card)**: the L3b card
  §3 P1 closes it with a three-way on-box resolution: (1) the vehicle wheel's bind-time
  KFD query, cus=32 (census log FACE-A line "[mlx-rocm] bound HIP device 0: gfx1201 …
  cus=32") — a named driver-view measurement ON THIS BOX; (2) the hardware FMA-peak
  capacity probe (chain-6f hipcc, in-run sclk sampling): sustained 2905.7 GFMA/s @
  3282–3319 MHz, W=16384 saturation curve flat W=16..512 / step at W=1024 = 32
  parallel waves → CU 32.06 at 2.83 GHz actual (64 CU would need 1.4 GHz actual —
  implausible) — a hardware wave-quantization measurement, not userland; (3) rocminfo's
  64 flagged as the userland marketing table, overridden by the on-box KFD/runtime
  view; the jasna 64-CU signal = a different R9700 bin. The contract's P1 requirement
  ("bank the NAMED measurement source … BEFORE the 82–84% figure is cited as a hard
  number") is met. Residual provenance note (labeled): the FMA/clk half (one 32-wide
  FMA3/clk/CU) is architecture-class + probe-corroborated, not a direct counter — the
  G2 harness cu-probe returned CU_COUNT=0/RC=0 (a degenerate enum index, recorded);
  the probe reaching 885.3 FMA/clk = 86.4% of the 1024 roof in a pure-FMA chain is the
  corroboration (a 2048/clk true peak would put the probe at 43% — implausible for a
  saturated probe). DERIVED (probe + class), correctly labeled in the card.
- **The d89-era "82.2–84.2%" re-scope** therefore stands as a hard number at its
  sampled window, and the committed-window figures (74.5% theoretical / 86.3%
  capacity) are re-derived above — the yardstick is now fully sourced.

## 3. THE ROW-EXACT CLAIM — source-verified; what it verifies and what it does not

**Source verification (stream kernel vs base kernel, 3e84320e..37a04f4, line-by-line):**
same k-tile sequence (`k = lane*WPER + i*STEP`, STEP = 32·WPER, WPER = 128/BITS — 5
iterations at K=5120, both kernels); same per-(m,c) 32-FMA la chain, q-major/j-minor,
`la += xn[q*8+j] * (ws[q]>>(4j))&0xF` (4-bit) / `xn[q*4+j] * (ws[q]>>(8j))&0xFF`
(8-bit) — byte-identical to the base; same ws[4] t1281 codegen-safe decode form
(`ws[q] = wp[q]` + inline shift+mask+cvt, the ROCm 10.0/clang-23 codegen-defect
dodging form); same weight-tile BYTES — the address expression
`&w[col*row_bytes + (k*BITS)/8]` is identical (preload at k = lane·WPER; wnext at
k+STEP; 16B uint4, 16B-aligned for this shape) — only the load TIME and the m-
deduplication (4x→1x) differ; same s/b scalar loads (per (m,c,k-tile), same
`col*ng+g` indices, M-fold reloads preserved — no dedup of s/b, matching the base);
same x-tile load (`&x[m*K+k]`, NLOAD uint4) + same lx chain with the F3-M4X
has_bias-only audit fix preserved verbatim; same `acc[m][c] += s*la + b*lx` update in
the same k-tile order (per-row accumulation ORDER invariant); same 5-stage
`__shfl_down` reduction + same T cast + same lane-0 write; col≥N guarded in both
(stream pre-zeroes the tile + `continue`s, base `continue`s before the load —
equivalent); the double buffer adds no FMA and no reordering (wnext is issued before
the m-loop of the SAME k-tile's FMA and swapped after; all loads `__restrict__`).
**FMA count invariance: VERIFIED** (M×N×K lane-FMA, same per-(m,c) order). The
dispatch (qmm.hip): `use_stream` = presence-gated env (DEFAULT OFF, zero behavior
change when unset — the base rows_msg kernel runs verbatim); stream-first branch in
LAUNCH_QMV_ROWS_MSG_GS; `rw = use_stream ? 6 : …` keeps the 6-wave block of record
(block split off in this arm, as claimed); `#undef LAUNCH_QMV_ROWS_MSG_S` after the
use site; the ride-along doc fixes (WAVE-21 F4: the stale "DEFAULT OFF" lines + the
wn[8]→ws[4]+v4[8] register-estimate comment) are comment-only and correct. The aab450b
numstat (28+/2- qmm.hip, 175+/0- kernel = 203 insertions) matches the card's "203
insertions" total (the card's per-file "+30/-2" is actually +28/-2 — F1e, 2 lines).
Base-file md5 claims re-verified: qmm.hip e18c87c7 and kernel 222ff0fe are byte-
identical at 2add222 and at main 3e84320e ✓ (the "d89 source state for the rows_msg
dispatch" claim holds; w311f's "qmm.hip LOG-CONSISTENT-WITH-BASE" concurs).

**What the in-build 4-arm bit-identity (MAXDIFF-VS-DEQUANT 1.504533 + ROW0-PARITY-
MAXDIFF 0.000488 across A/S/H/N = the d89 census values verbatim) VERIFIES:**
(i) the streaming kernel is numerically BIT-IDENTICAL to the base rows_msg kernel in
this build at the measured shape — the −6.3% is pure timing, the dispatch change is
numerically inert; (ii) cross-BUILD determinism: the new 2add222+aab450b tree +
toolchain reproduces the d89 wheel's census values bit-for-bit on this shape — the
N arm (no stream env, same wheel) matches the d89 census, so the 2add222 tree state
itself does not perturb rows_msg numerics; (iii) the row0-parity state (0.000488,
the pre-existing 1-ULP-class rows-vs-per-row state of record) is inherited by the
stream arm without regression.

**What it does NOT verify:** (i) e2e token-stream identity (ALLTOKS 272fc82b) on the
new wheel — the G1 canary is an e2e face and could not run (prewarm fault); row-exact
at the isolated op ≠ the full decode stream; (ii) M=2/M=3 under the stream arm — the
dispatch band is M=2..4 (rows_ok), only M=4 was measured in G2 (the kernel's m-loop
handles M generically and the row-exact argument transfers, but it is unmeasured);
(iii) the 8-bit instantiation (compiled via the BITS=8 template arm, G2 was 4-bit);
(iv) absolute correctness vs an fp32 reference — 1.504533 is the 4-bit quantization-
error magnitude; bit-identity across arms shows determinism, not accuracy (inherited
from the d89 census acceptance); (v) other shapes in the rows band (K≠5120, N≠17408)
on the new wheel — the base kernel's row-exactness on them was certified in the W1-FIX
battery on d89; the stream arm is unmeasured there. The card scopes the claim to the
isolated M=4 shape correctly; the e2e-lossless face is what K3 blocks.

## 4. THE G1 FAULT FORENSICS — the faulting path IS different code across the two
build states; the "[t4r] prewarm tree trace" is an in-kernel per-block printf flood
(F2 — the load-bearing finding of this review)

**The faulting kernel, identified from the signature in source:**
`mul_mat_q<(ggml_type)12, 128, false, (ggml_prec)30, false>` = the ported (llama.cpp-
lineage, mmq port family) GEMM with **ggml_type 12 = GGML_TYPE_Q4_K** (the ported
ggml.h enum: Q4_K = 12 — matches the D2 record's "Q4_K mul_mat_q (ggml_prec)30") and
**ggml_prec 30 = GGML_PREC_Q8**. The RDNA4 config table entry for this instantiation
is `CASE(GGML_TYPE_Q4_K, 256, 2, 128, 128, SRAM_LAYOUT_Q8_1, MMQ_ITER_K,
stream_k=false, fallback=false)` → nthreads 256 = workgroup [32,8,1] ✓; I = 128;
stream_k = false → the XY-tiling launcher, grid (ntx, nty, 1) = (ncols_max/J,
nrows_x/I, 1): [128,640,1] ✓ decodes to N = 128×128 = 16384, M = 640×128 = 81,920
(at cfg.I=128 — the A2 [cfgq4k] dump records cfg.I=128 + nbytes=57856 for a sibling
stage4k shape, confirming the I/smem class) — the large-M MTP 4-bit draft-head
stage4k prewarm GEMM (K = 5120 class, before any measured round). On gfx1201
(AMD_WMMA_AVAILABLE) `use_mma_data_layout()` = true, so the Q4_K mma-data-layout
binding (mmq.cuh) selects **`ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma`** as this kernel's
vec-dot — the function containing the `[t4r]` printf. The `[stage4k] mmq-launch`
fprintf the card saw is `if constexpr (type == GGML_TYPE_Q4_K)`-gated — it prints
only for this kernel family, confirming the launch identity. smem 57856 B =
mmq_get_nbytes_shared for this config (= group_seg ✓).

**The [t4r] delta (F2):** at 2add222, `#define DBG_T4K 1` is checked in unconditionally
at the top of `mmq-vec-dot.cuh` (line 3, "PATCH60-TMP") and `mmq-load-tiles.cuh`
(line 1, "PATCH61-TMP") — T3322-era debug work (2026-11-15/16; the define entered the
recorded tree via the 54cf25f vendor sync of the on-box SoT state dcd1c69). It compiles
into the faulting kernel: (a) the `[t4r]` block inside `ggml_cuda_mmq_vec_dot_q8_1_
q8_1_mma` (mmq-vec-dot.cuh:368–378) — the Q4_K mma-layout vec-dot; (b) the `[t4k]`
block in the q4_K dp4a vec-dot; (c) the `[t4l]`/`[t4l5]`/`[t4w]` blocks in the q4_K
load-tiles; (d) an UNCONDITIONAL (not DBG_T4K-gated) `if (blockIdx.x < 0)
printf("T4L-MARKER-72")` dead-code marker in the same load-tiles function. Crucially,
the `[t4r]` gate is `threadIdx.x==0 && threadIdx.y==0 && i==0 && j==0 && k0<40` — it
carries NO blockIdx condition, so EVERY block of the 81,920-block grid executes the
branch and thread (0,0) prints ~32 lines (2 k00-values × 16 l-values) per launch —
~2.6M lines per stage4k GEMM. The observed 47–49k flushed lines (last line "l=6", the
trace's l index) = the pre-fault flush of that flood. So the card's "the 47–49k-line
[t4r] prewarm tree trace (d89 = 0 lines)" is correctly identified as THE 2add222
tree-state delta the d89 wheel lacks, but it is MISCHARACTERIZED as a "prewarm tree
trace": it is a per-thread debug printf INSIDE the faulting kernel, emitted during
prewarm. It changes nothing in the prewarm GRAPH — the prewarm graph is driven by the
same banked core 10c1b831 across all wheels (d89/A2/step-A/S0/L3b all stage the same
core; the model and the stage4k shapes are identical); what it changes is the faulting
kernel's BINARY: an active per-block HSA-printf workload (output-buffer writes from
every block) + codegen/register delta (printf-argument liveness: dmA/dsB half2, C0
int, in the innermost WMMA mma loop of a 57,856 B group-segment kernel; private_seg
304 B is the trace-carrying kernel's private segment).

**Different code or same code — the build-state-delta question:** DIFFERENT, in three
independent ways:
1. **2add222-class (ALL faulting builds) vs 20cf80d (the G1-clean W3.1.1 build)**: the
   faulting kernel family differs by 275 lines — mmq.cuh 87, mmq-vec-dot.cuh 40,
   mmq-load-tiles.cuh 148 (mmq.hip 348 host-side, T3388-era). In the faulting vec-dot
   function specifically: the DBG_T4K trace blocks (above); the tile_C data layout
   (2add222 = `DATA_LAYOUT_J_MAJOR`, 20cf80d = `DATA_LAYOUT_I_MAJOR` — 4 sites); the
   C→(i,j) index mapping (2add222 = `tile_C::get_i(l)` with the "93 fix" comment: the
   x scale row is the C tile-row index on gfx1201, 20cf80d = `8*(threadIdx.x>>4)+l`);
   the mma C-accumulator zero-init (`tile_C Cm[2] = {}` in 2add222 — the build96
   "uninitialized tile_C C reads C as input accumulator → per-k-block garbage" fix —
   vs bare `tile_C Cm[2];` in 20cf80d). All 10 verbatim S0-class faults of record
   (S0 2/2 + step-A 3/3 + A2 1/1 + D2 1/1, per the D2 amendment's "7/7 across FOUR
   distinct build states", + L3b 3/3 = 13/13) are 2add222-class mmq-family builds
   (S0 = plain 2add222, mmq.hip at its 2add222 md5 d6f365fc; step-A/D2 = 2add222 +
   mmq.hip 3883b4f5; A2 = 2add222 + mmq.hip 3883b4f5 + kqfg ed585d1d; L3b = 2add222 +
   aab450b — NONE of the overrides touch mmq-vec-dot.cuh/mmq-load-tiles.cuh/mmq.cuh,
   so the trace-carrying fragments are common to every faulting build). The only
   recorded G1-PASS rebuild (W3.1.1, 20cf80d tree) and the d89 artifact (0 [t4r]
   lines) are on the other mmq-family state.
2. **2add222 vs the d89/11-21 state**: the 11-21 mmq.cuh is KNOWN-different and
   LOST — w311f STAGE 0: "11-21 mmq.cuh = base + substantial T3322-era delta incl
   [t4y1] debug block, lost" (the [t4y1] block exists in no recorded tree; the d89
   binary printed no [t4r]). So the 11-21 faulting kernel is a third state — also
   different from 2add222's.
3. **The A2-named files are small, and A2 resolved against them**: kqfg ed585d1d vs
   2add222's 548eb92f differ ONLY in the 3b-2' A/B hook block (the `kqfg_ab_gemm`
   extern-C + canary, 34 lines — re-verified by diff: zero other content delta); and
   ed585d1d + mmq.hip 3883b4f5 are BOTH the 20cf80d/W3.1.1 tree files (verified:
   20cf80d:kquant_file_gemm.hip = ed585d1d; 20cf80d:mmq/mmq.hip = blob fb099132, whose
   md5 is 3883b4f5 per the A2 card's mirror-blob record). The A2 terminal's ruling —
   the kqfg-definition/LD_PRELOAD class is NOT the owner (step-A without the hook
   faults 3/3; A2 with it faults 1/1; presence/absence does not discriminate) — stands,
   and the L3b card's citation "the owner axis = the kqfg-definition/LD_PRELOAD class
   per the A2 terminal" reads the A2 ruling one direction off (A2 ruled that class
   NOT the owner; the owner = the unrecorded recipe/build-state residual, "the
   265055a class") — F3, citation-accuracy, minor.

**The owner is thereby NARROWED from "unrecorded residual" to a named, git-recorded
delta in the faulting kernel itself.** Top owner candidate: the DBG_T4K per-block
printf flood (the only delta that is an ACTIVE RUNTIME WORKLOAD — HSA printf buffer
writes from 81,920 blocks — in the faulting class, absent from the clean class, inside
the exact faulting kernel, at the fresh-VA/prewarm-l=0 class of the S0 signature;
removable by a one-line `#define` flip). Secondary candidate: the J_MAJOR/get_i/
zero-init "93-fixed" codegen state (it changed the faulting kernel's mapping; the
20cf80d pre-port I_MAJOR state runs clean but SLOW — see F4). Mechanism for the HSA
memory fault (private-segment/printf-buffer interaction at a fresh VA under a 57,856 B
group-segment kernel on gfx1201 under the 10.1 userland) is HYPOTHESIS-grade from
zero-GPU — that is exactly what the option-(2) S0 root-cause leg owns. Note also: the
W3.1.1 SLOW class (30.88 t/s) sits on the I_MAJOR/non-zero-init state — consistent
with that state being both the clean-prewarm AND the slow state, i.e. the 11-21 d89
state was most plausibly J_MAJOR (fast, 42-class) WITHOUT the active trace (clean) —
the perfect state = {93-fixed mapping} × {no active per-block printf}. DERIVED
hypothesis, labeled as such; it is the single most testable prediction in the record
(a 2add222-class build with DBG_T4K=0 should prewarm clean).

## 5. THE EXONERATION LOGIC — sound; no missing control for the streaming kernel

The card's exoneration: "the fault fires identically without the stream env (arm N),
and the faulting path (draft-head stage4k) is not the rows_msg dispatch." Assessment:
- **Arm N (same wheel, no stream env) is necessary but not, on its own, sufficient**:
  it excludes the env-gated DISPATCH selection (the streaming kernel is neither
  selected nor launched in arm N), but the shared-build confound persists on its face
  — wheel 0c3d4eef changed other things too (the 2add222 tree state, the 36 compiled-in
  streaming symbols as dead code, the 38b5bf51 shim, the mirrored mlx72 toolchain).
  Arm N alone would exonerate "the stream env + its dispatch branch", not "the
  streaming code" in the strongest sense.
- **What completes the exoneration (all on record, none stated as a single sentence in
  the card)**: (a) SOURCE CONTAINMENT — the entire L3b streaming delta (aab450b:
  qmm.hip 28+/2-, qmv_rows_msg_kernel.hip 175+/0-) touches ONLY the rows_msg family;
  the faulting `mul_mat_q`/mmq family files are byte-identical between L3b and the
  earlier 2add222-class faulting builds (verified: the branch diff is the two
  rows_msg files + the card; 77e11ce adds only the 531-line build-manifest
  CMakeLists.txt — byte-identical to the .upstream copy, the t3673 death-cause file —
  + drops a 2-line scratch tld.cpp; no kernel-family content change); (b) PRIOR-ART
  CONTROL — the pre-L3b 2add222-class builds (S0 2/2, step-A 3/3, A2 1/1, D2 1/1)
  fault VERBATIM (same kernel, grid, wg, private/group seg) with NO streaming code
  present at all — the 7/7 (13/13 incl. L3b) record is the control arm N should have
  been. The card cites the A2/D2 signatures verbatim, so the prior-art fact is in the
  record; the missing step is the explicit sentence "the streaming diff does not touch
  the faulting kernel family, and the pre-L3b 2add222-class builds faulted without it
  — the streaming code is exonerated by the record, not merely by arm N."
- **The genuinely missing control (for the fault OWNER, not for the streaming kernel):**
  a 2add222-class build with the DBG_T4K define flipped off (or the three mmq fragment
  files reverted to the 20cf80d state) — the minimal-delta experiment that would
  separate the trace from the rest of the 275-line mmq delta. It is not pre-registered
  anywhere in the record; the in-flight L3c substitutes a COARSER control (the entire
  2add222-class mmq delta removed, see §6), which is a clean binary split on
  "2add222-class mmq state vs clean prewarm" but does not isolate the trace within the
  delta. If L3c's G1 passes, the minimal-delta confirmation (one `#define` flip, one
  build) is cheap and would close the B3 artifact-anchor class with a named owner; if
  L3c's G1 fails, the DBG_T4K hypothesis is dead and the owner is outside the mmq
  kernel family (env/toolchain/host-staging class — the T3388 mmq.hip 348-line
  host-side delta + the CL/CMakeLists deviation + the lapack/shim set) and option (2)
  becomes the primary axis.

## 6. THE WHAT-IS-OWED PATH — option (1) is the correct next leg; the in-flight L3c
executes it on the right base; two caveats were not pre-registered

**Option (1) — the d89-equivalent rebuild with the A2-named state (kqfg ed585d1d +
mmq.hip 3883b4f5 + 11-21 toolchain) — WHAT IT PROVES:** that the streaming e2e faces
(G3 t/s + the INSTR in-context wall = the K1 inputs) are measurable on a G1-passing
wheel; the e2e claim lands wheel-relative (stream arm vs same-wheel base arm vs same-
session d89 control). The file-level spec is ambiguous on the TREE BASE (the named
files are the W3.1.1/20cf80d tree's own files — verified in §4 — so "the A2-named
state" can be read as the A2 execution (2add222 base + the two overrides = a
recorded-FAULT state: A2 1/1, S0 2/2, step-A 3/3) or as the W3.1.1-class execution
(20cf80d-family base, where the named files are native = a recorded-CLEAN state: W3.1.1
G1 PASS). The L3b card's "so G1 can pass" is only supported by the clean-class reading.
**The in-flight L3c resolves the ambiguity correctly**: it builds from the lane-tree
HEAD 9a25a92 (T3388 lineage) working state, where kqfg ed585d1d is committed and the
surviving working mmq.hip is 3883b4f5, and — verified in this review — 9a25a92's
mmq.cuh / mmq-vec-dot.cuh / mmq-load-tiles.cuh are BYTE-IDENTICAL to 20cf80d (the
G1-clean W3.1.1 kernel family: no DBG_T4K, the I_MAJOR pre-port mapping), while the
rows_msg base kernel is byte-identical to 2add222's (the 74-line T3388 delta is the
opt-in-default-OFF M4DP4A block in qmm.hip + the sibling qmv_wide_dp4a_kernel.hip —
the default dispatch is byte-identical, so the L3c A/B arms run on the same base as
the L3b A/B). The streaming drop-in is clean (git apply --check OK; in-tree commit
7232c5f; use_stream ×3 + LAUNCH_QMV_ROWS_MSG_S ×5 anchors re-verified post-commit per
the L3c card). L3c pre-registers the 2×2: L3b = {2add222-class state} × {S,N} = both
fault (recorded); L3c = {clean d89-equivalent state} × {S,N} = "if the S0 fault
recurs → cell 4 lands the exoneration or the defect, MEASURED not claimed." That is
the correct experimental design for the next leg.
**Option (2) — the S0 root-cause on the stage4k path (fresh-VA class) — WHAT IT
PROVES:** the fault mechanism and its owner (with the F2 DBG_T4K flood as the named
first candidate — the cheapest discriminating experiment is the one-`#define`-flip
2add222-class build); a surgical fix that PRESERVES the 42-class base (the J_MAJOR
"93-fixed" state is the fast state — the d89 42.4 class; a DBG_T4K-off 2add222-class
rebuild would be the d89-equivalent 42-class wheel the line has chased since 11-27) →
the streaming e2e face on the 42.16-class base is the strongest form of the claim
(contract band 44.6–46.7 t/s = 63.5–66.5% of anchor) AND permanently closes the B3
artifact-anchor class that has blocked five rebuild legs (S0/step-A/A2/D2/L3b).
**WHICH IS THE CORRECT NEXT LEG:** option (1), for the mission as ordered (the
decode-gap line wants the streaming e2e face; the op order is code-fix-first; the
contract's K1 tail binds no second streaming build THIS leg, and L3c is the owed leg,
not a second streaming build — it is the rebuild leg). Option (2) is the fallback,
now with a named starting hypothesis (F2) instead of "unrecorded residual". The K1
input question: **YES — the e2e face requires a G1-passing wheel before any
launch-batching claim**: K3 (G1-break = arm excluded from ranking, the hard gate) +
the K1 tail ("the next named candidate on a G1-passing wheel is launch-batching …
ONLY if the streaming e2e face lands >180 us OR t/s <45") + the fact that the G3/INSTR
vehicles share the faulting prewarm phase (running them on a faulting wheel only
re-records the fault). Launch-batching (613 ops/step, +2–4% class) is a separate leg
on a G1-passing wheel, gated on the streaming e2e face landing at the thresholds.

**Caveats the L3b card did not pre-register (F4 — the primary next-leg risk):**
(i) **The SLOW class.** The W3.1.1 precedent (20cf80d-class tree, G1-clean) measured
30.88 t/s vs the 42.11–42.41 class (G2 MISS; same-venv d89fe540 baseline 42.40 in-
session; owner NEVER NAMED — shim axis resolved as 38b5bf51-in-both and excluded per
w311b, CL/dot4 axes ruled out by the 30.8x ablation; "delta = rebuilt vs the 11-21
lib"). L3c's kernel family = W3.1.1's byte-identical → the SLOW class is the standing
prediction for L3c's e2e base. The contract's K1 kill-face thresholds are ABSOLUTE
("in-context dominant-shape wall >180 us OR e2e t/s <45"): on a 30-class base, the
streaming arm's t/s (~32.4–34.0 even at +5–10%) lands <45 MECHANICALLY — K1 would fire
and void the streaming leg even though the streaming fix works (−6.3% isolated,
e2e-positive wheel-relative). The pre-registration owed: if L3c's G1 passes but its
e2e base is 30-class, adjudicate K1 on the wheel-relative faces (stream vs base on the
same wheel + the INSTR wall, which is per-op and less exposed to the SLOW confound if
the SLOW owner is per-step/launch-class rather than GEMM-class) and treat the absolute
t/s<45 as SLOW-confounded — or re-base the claim on a DBG_T4K-off 2add222-class 42-
wheel (option 2 + the F2 flip), which is the only path to the 63.5–66.5% band on
absolute t/s. (ii) **The CL/CMakeLists axis (L3c gap 9).** L3c builds with the
lane-tree deviant CMakeLists.txt (the tracked-modified lane deviation — the w311b
backup is literally named rocm-CMakeLists…deviance.bak; the t3674/L3b l3-tree builds
used the untracked .upstream copy and never hit the new find_dependency(rocrand) edge
— now closed with rocrand 4.2.0.70200). The W3.1.1 SLOW-class exploration ran a
"4-variant CL table" — the CL is a live axis in the SLOW record, and L3c's build
inherits the lane deviation. Not a fault-owner candidate (build-manifest class), but
it belongs in the SLOW-class owner shortlist if L3c lands slow.

## 7. Findings summary

- **F1 (minor, rounding/wording class)**: §1 "roof 119.5 us" vs 2990.7 (consistent
  value 119.2); §1 "83.8% at 2.616" vs §3 "83.5%" (recomputed 83.2–83.5); "the roof
  drops 15.6% faster than the wall" (15.66% = the theoretical/capacity gap, exact and
  clock-invariant; not a roof-vs-wall rate-of-change); "42.16 t/s = 60.4% of the
  70.21 anchor" (60.0%; 60.4% = the 42.41 class); aab450b "qmm.hip +30/-2" (actual
  28+/2-, 203-insertion total correct); "-6.3% (inside the contract's own +5–10%
  prediction band)" borrows the e2e band for the isolated face (magnitude in-band;
  the isolated face's own cap is 16.6%). None load-bearing.
- **F2 (load-bearing for the next leg, DERIVED from tree-state reads)**: the
  "[t4r] prewarm tree trace" is an active per-block printf flood INSIDE the faulting
  Q4_K mul_mat_q kernel (no-blockIdx gate → ~2.6M lines per launch; 47–49k = pre-fault
  flush), compiled by the unconditional `#define DBG_T4K 1` (PATCH60-TMP/PATCH61-TMP)
  checked into the 2add222 tree and absent from every clean-class state (20cf80d,
  aed6a25, 9a25a92); the faulting kernel family differs by 275 lines between the
  faulting and clean classes (trace + J_MAJOR/get_i mapping + C-accumulator zero-
  init); the DBG_T4K flood is the top owner candidate of the B3 artifact-anchor class
  (one-`#define`-flip testable). The prewarm graph is unchanged (same core 10c1b831
  across all wheels).
- **F3 (minor, citation accuracy)**: "the owner axis = the kqfg-definition/LD_PRELOAD
  class per the A2 terminal" — the A2 terminal ruled that class NOT the owner (owner
  = the unrecorded recipe/build-state residual, the 265055a class); F2 now names part
  of that residual.
- **F4 (primary next-leg risk)**: the W3.1.1 SLOW class (30.88 t/s, owner unnamed) is
  the standing prediction for L3c's e2e base; the contract's absolute K1 threshold
  (t/s <45) fires mechanically on a 30-class base even if the streaming fix works —
  pre-register the wheel-relative K1 adjudication; the lane-deviant CMakeLists (gap 9,
  the W3.1.1 4-variant-CL axis) belongs in the SLOW owner shortlist.
- **F5 (minor, completeness)**: the exoneration section should state the two facts
  that complete it (the streaming diff's source containment in the rows_msg family;
  the 7/7 pre-L3b fault record without streaming code) — both are in the record, the
  single sentence is not. The missing minimal-delta control (DBG_T4K-off 2add222-
  class build) is named in F2; L3c's coarser family-level control is a valid
  substitute for the binary split.
- **F6 (framing)**: the row-exact claim's scope is correct as written (isolated M=4
  shape, in-build); the e2e-lossless face (272fc82b 3/3) remains unverified on the
  new wheel by the G1 break — the K3 exclusion is the correct accounting, and the
  M=2/3 + 8-bit + other-shape stream-arm faces are unmeasured (relevant only if the
  stream env is enabled on those paths — the default-off dispatch makes them inert
  for the d89-class wheels).

## 8. Check lines

- VERDICT (CODE angle): **PASS** — the fix-number face is exact (−6.3%; 73.9/78.9%;
  +5.0/+5.7pp; 82.2–84.2 band reproduction; 74.5% committed-window; all roofline
  arithmetic re-derived); the WAVE-21 F1 CU-provenance gap is CLOSED (on-box KFD
  cus=32 + capacity-probe wave quantization 32.06 CU + rocminfo-64 override, the
  contract's P1 named-source requirement met; the FMA/clk=32/CU half is probe-
  corroborated class, labeled); the row-exact claim is source-verified and correctly
  scoped; the G1 artifact-anchor ruling is SUPPORTED and NARROWED (F2); the
  exoneration is SOUND (F5); the what-is-owed option (1) is the correct next leg and
  the in-flight L3c executes it on the right tree base with the right 2×2 pre-
  registration (F4 caveats owed). Findings F1–F6 are all minor-to-next-leg; none
  overturns the terminal.
- NEXT-LEG CALL: proceed with L3c (option 1, lane HEAD 9a25a92 class + A2-named
  state + streaming drop-in) — G1 canary 272fc82b 3/3 + zero S0 fault first, then the
  G3 + INSTR faces on the stream arm vs the same-session d89 control; pre-register
  the SLOW-class wheel-relative K1 adjudication (F4); if G1 passes, the DBG_T4K-off
  2add222-class build is the named optional confirmation (F2) and the path to the
  42-class e2e wheel; if G1 fails, option (2) (S0 root-cause) is primary with the
  F2 candidate refuted and the owner axis = env/toolchain/host-staging (incl. the
  T3388 mmq.hip 348-line host-side delta + the CL deviation).
- Zero-GPU: reads only from /srv/fleetwork/mlx-rocm.git + the shared-object-DB worktree
  (lane tree states 2add222/20cf80d/9a25a92/aed6a25 as local objects), the two
  contract URLs, and `git show`/`diff`/`md5sum` arithmetic; no box engagement, no GPU,
  no build. Box-recorded numbers (G1/G2 raws, P2 windows, [cfgq4k] dumps, lib md5s,
  symbol counts) are accepted as recorded and cross-checked for internal consistency
  only.
- Hygiene: this report touches no code files; `uv run ruff format --check .` = "107
  files already formatted", `uv run ruff check .` = "All checks passed!" at 37a04f4;
  `uv run python scripts/size_ratchet.py --base 3e84320e` = "SIZE GATE: OK (4
  ratcheted)"; kernel file 488 non-blank (< 800, no ratchet entry needed; +169 vs
  base — the god-file rule is satisfied: the new kernel lives in the named module
  qmv_rows_msg_kernel.hip, the qmm.hip additions are the 29-line dispatch wiring in
  the established dispatch block); card 371 non-blank (< 800); branch from main
  3e84320e; no push to main (branch only); author = fleet identity (cloudy).
- persona: 0 (no first-person persona terms in this report's findings; the verdict
  phrasing is record-class).
- wrap: flowing, one paragraph per line, no mid-paragraph wraps.
