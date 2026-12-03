# D2/D3 acceptance owner read: mmq N=17408 numerics vs qmv (franky, 2026-12-03, zero-GPU; CLOUDY-named item, the c1restripe terminal follow-up)

Scope (the discriminator as written by the orchestrator): is the N=17408 band a different kernel path (mmq vs qmv) with a different numeric class, or does the collapse sit in the J-tile config / the P2 staging / the epilogue fix? Zero-GPU: code read on the adopted vehicle tree (c1restripe-adopt @ c318a6e, GH + mirror; the box applied commit 76c1415, same content) + the banked measured faces. No build, no fire.

## Verdict

**The D2/D3 acceptance behavior on the M=4 verify band is owned by the kernel-path NUMERIC CLASS (mmq R6 double-requant vs qmv direct-dequant) - NOT by the J-tile config, the P2 staging, or the epilogue.** The mmq R6 route (the B/C band vehicle) requantizes BOTH operands (x bf16 -> q8_1, w q4_K -> wq4 repack) into the INT8-fragment path; the qmv routes (rows-msg = A, mr3 = the adopted arm) decode the weights once to float and FMA in f32 (single-quant, dequant-reference-adjacent). The acceptance delta tracks that class. The second-order owner (the adopted mr3 vs A rows-msg improvement) is the CODEGEN-LEVEL in-family numeric delta (near-tie class), not a numeric-class change.

## 1. Kernel-path map (code, file:line)

- The M=4 verify band shapes are TWO: the MLP gate/up (N=17408 = intermediate_size, K=5120 = hidden_size, 64 layers x 2 projections) AND the lm_head (N=248320 = vocab_size, K=5120) - both qualify the band gate (M in [2,4] && N >= rows_min_n 16384 && K % 32 == 0, qmm.hip rows_ok). The argdump face confirms the logit vector: len=248320 per row (the vocab).
- A vehicle (M4ROWEXACT=0): both band shapes run the qmv rows-msg kernel (WARPS_T=8 default, qmm.hip:4448 rw selection; WAVE-30 3a banked).
- ARM 2 (M4ROWEXACT=1, the adopted default): M=4 skips rows-msg (qmm.hip:4431 rows_ok && !(m4rexact && M==4)) and falls to the m3ok dispatch (qmm.hip:4564: 4-bit, M in [2,4], the W1-FIX default-ON gate) -> the BASE qmv_wide_mr3_kernel (qmm.hip:4589); the pref variant (qmm.hip:4573) fires only with M4PREF=1 (the B(a) gate) - R4 ran the base kernel.
- B/C arms: the band re-armed onto the mmq R6 route (env-gated MLX_ROCM_MMQ_C2BAND / the C1b class) - the Q4_K x Q8_1 recipe (qmm.hip:3800-3833 region: q8_1 x q8_1 INT8 WMMA, in-order K lanes, I=128/J=128/nthreads=256, smem 57856B; the repack dequants v = q*scale + bias, bias = 0 when the graph has none).
- The mmq R6 route is DEFAULT GATED to M > 8 (qmm.hip:3805-3808, the WAVE-29 comment): "the small-M decode/verify band runs the QMV rows_msg kernels" - the B/C arms are the only vehicles that put the M=4 band on mmq.

## 2. Numeric-class structure (the code read)

- **qmv family (rows-msg / mr3 / mr3-pref) = single-quant class.** w q4_K -> float via the shift+mask+cvt chain ((wp[q] >> (4*j)) & 0xF -> float, no re-quantization); x bf16 -> float; f32 FMA accumulation in q-major/j-minor order (rows-msg: la += xn[h*16+t] * wn[h][t] over t=0..31; mr3: la += xv * wn[q*8+j] over q=0..3, j=0..7 = the same t-ascending order); per-k-tile affine acc[m] += s * la + b * lx; 5-stage shfl_down lane reduction; T-cast store. Weights quantized once (source); activations full-precision.
- **mmq R6 = double-quant class.** x bf16 -> q8_1 requant (the g_xq81_cache class, the x-side staged quant); w q4_K -> wq4 repack (the g_wq4_cache); INT8 WMMA fragment accumulation (q8_1 x q8_1, in-order K lanes, I/J=128); the dequant epilogue v = q*scale + bias. BOTH operands re-quantized; the W29 in-tree comment (qmm.hip:3800-3833): "the x q8_1 requant token shift is inherent to the int8-fragment path" (banked: the LEG-3 A/B measured it; the M-tile floor 12/16 dead rows at M=4 = the 12.7x cost face, separate from the shift).
- The classes differ in the quantization depth (one vs two requant passes) and the accumulation substrate (f32 FMA vs INT8 fragment) - the acceptance-relevant logit delta is the requant error of the R6 class, the W29-inherent token shift.

## 3. Measured acceptance faces (banked + c1restripe terminal)

- A (qmv rows-msg w8): D 119/116/116, TPK 3.742 (the banked A face; reproduced x4 in the c1restripe fire: R1/R2/R2b/R3 ALLTOKS 4d5ec3c0a0bc).
- B/C (mmq R6 band re-arm): the D-collapse class - the C2 D2 collapse owns the -50 tokens (the W44-HARNESS IDENT arithmetic: 479-429 = 50 = (3.742-3.344) x 128); B == C bitwise = systematic, not near-tie-noise (the banked owner read, ACCEPTED).
- ARM 1 (qmv rows-msg w3): 119/116/116 - bit-safe to A (IDX-IDENTICAL 363 rows, t4r=0 x4) - the scheduler face (wave count) does NOT move acceptance.
- ARM 2 (qmv mr3 base, adopted): 123/120/119, TPK 3.828, TOKS 490 - above A on all three depths.
- The draft side is M=1-invariant (banked): the draft-head GEMMs run at M=1, outside the band gate -> the draft tokens are identical across band-route changes -> the acceptance delta is owned by the VERIFY-side logit numeric class = the band GEMM routes (the lm_head direct + the MLP gate/up via the hidden state).
- The pattern: direct-dequant class (qmv) = the A class or above (119-123); requant class (mmq R6 band) = the collapse class (the D2 -50). Acceptance tracks the numeric class, not the kernel's scheduler face.

## 4. Exonerated (the J-tile / P2 staging / epilogue branches of the discriminator)

- **J-tile config:** the band shapes run J=128 (the [cfgq4k] faces: "M=4/512 N=17408 K=5120 J=128 nthreads=256 cc=16781825"; the B/C 66048 M=4 lines = 128/verify x 516 calls at J=128). The J<16 wild-store epilogue DEFECT class (the W37 D1 fix dd791828: the write_back_mma store clamp + sum[] sizing) is the small-N tail (N=48, the J=4/8 class) - the band N=17408/248320 never runs J<16. The mmq-config-rdna4.cuh M=4 adaptive J=16/I=64 config = the LEG-3 cost face (12.7x slower; the WMMA M-tile floor 12/16 dead rows) - a cost class, not an acceptance class (the LEG-3 A/B measured cost; B == C bitwise across the config).
- **P2 staging:** the cached-staging variant = C2 phase 2 (PARKED per the W44-STRATEGY redirect: refuted pre-build, 44.4 t/s = 63% of the anchor even at zero staging cost - a cost face). The staging spike = the (d) face (the i=0 re-stage, the B/C 364-371ms vs the A none; -3.4% e2e band-specific) - a cost/staging class. The adopted vehicle carries the ARENASPLIT negative control clean (arena_alloc ms=0; rows_msg_no_arena; no repack_miss/rep_hit on the band units) = no staging events on the band.
- **Epilogue:** the affine application (acc += s*la + b*lx, graph bias = 0) is structurally identical across the qmv routes (the row-exact contract, the verbatim qmv_wide transcription). The mmq R6 epilogue = the dequant v = q*scale + bias (bias 0). The epilogue is not the collapse owner: B == C bitwise = the systematic numeric class INSIDE the int8-fragment path (the W29-inherent shift), not an epilogue/bug delta.

## 5. The in-family delta (adopted mr3 vs A rows-msg) - the second-order face

- Source level: both kernels claim the verbatim qmv_wide traversal (rows-msg: the per-row math audit, the hoisted wn[2][16] codegen-safe form; mr3: the bit-identity contract header, "per-row math is the EXACT qmv_wide_kernel traversal per (row, column)... every row output is bit-identical to the per-row kernel"). Same k-tiling (lane*32 stride), same t-ascending FMA order, same cvt chain, same per-tile affine, same shfl_down epilogue.
- Binary level: the measured face = the near-tie shift (first-flip margin 5.625, MINMARG 5.531 over all 125 in-reference flips, 125/125 flips; the improved D 123/120/119; deterministic x4) - NOT bit-identical in the compiled binary. The owner = the codegen-level numeric delta: the decode-array form differs (mr3 wn[32] flat, the t2011 original; rows-msg wn[2][16] hoisted, the t1281 codegen-safe class that dodges the qnan-poisoning defect in the rows-msg position) + the inline x-decode (mr3) vs the hoisted xn float array (rows-msg) -> per-kernel FMA contraction/scheduling of the same source order. Magnitude = the ULP-class logit shift -> only the near-tie argmax positions flip (the G1 fallback face: 5.625 <= 10.5625) - the near-tie class, not a numeric-class change (both are the direct-dequant class).
- The scheduler-only control (ARM 1: w3 vs w8, same source) = bit-safe (IDX-IDENTICAL, t4r=0 x4) -> the wave/block config does not move the numerics; the kernel swap (mr3) does, at the codegen level.

## 6. Implication (carried)

- The acceptance lever = the numeric-class route change (requant -> direct-dequant): the adopted mr3 arm already rides it (D above A, the stream near-tie class). The G1-purity option (full-chain bit-safety, the parked ARM 1 rows-msg w3) rides the COST (71.6 vs the 67.74 bar) - the parked option stands per the ruling.
- The cost lever (the K-split op-stance item, the 86.6% GEMM-wall band class) attacks the COST, not the acceptance - the two levers are independent on the measured face.
- If a future band vehicle re-arms the mmq R6 route (e.g. a J-tile whole-population vehicle), the D2/D3 collapse returns by construction (the numeric class, the W29-inherent shift) - the route is the acceptance owner, the config is not.

## Check lines

- Persona-leak (tree + this card, the standing pattern set, git author fields exempt): 0 hits.
- Line-wrap (this .md, the repo detector scope): 0 wrapped lines.

## RULING (CLOUDY, landed 2026-12-03): ACCEPTED - the W43(6) thread CLOSES

(1) OWNER = the route numeric class - three consistent sources agree: the W44 code verdict (file:line), this zero-GPU read (the named discriminator), and the measured c1restripe arms (both qmv-family arms restore acceptance: ARM 1 == A, ARM 2 above A; the build-4 mmq R6 arms collapsed D2/D3 90.6 -> 68.8/53.9). (2) EXCLUSIONS STAND: J-tile (band J=128; the J<16 defect = the small-N tail) / P2 staging (cost face; the ARENASPLIT negative control clean) / epilogue (structurally identical across the qmv routes; B == C bitwise = the systematic class inside the int8-fragment path). (3) THE TWO-SHAPE BAND = BANKED: the draft logit GEMM is inside the band - the acceptance decision itself rides the route numeric class (the draft near-tie margins move with the route). (4) IMPLICATION: the adopted arm (mr3) already rides the in-family best numeric class = the decode lane is at the IN-FAMILY ACCEPTANCE OPTIMUM (51.64 = 73.5%); NO further acceptance lever inside the existing family; the remaining >=10% mover = the K-split (the op-stance carry; its G1-break-by-construction is now explained = the route numeric class change). NO WAVE. Read card banked (3d56716 on d2d3-owner-read-20261203; branch push, no PR - ONE-PR stays 1).
