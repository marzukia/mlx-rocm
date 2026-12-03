# c1restripe terminal verdict: PASS on ARM 2 (M4ROWEXACT) (franky, 2026-12-03, per the pre-reg spec v1.1 @ 61b1b43)

Fire window: 2026-12-03 07:16:51-07:48Z, box GPU[0], card-0-only fence (gpu.lock.session + gpu.lock.0; the card-1 lane kept clear). Vehicle: stage-c1rst = the A stage tree (572db7d, the fast-mode f6f88d23 lineage) + the ARENASPLIT printer lib c30f84d4e66a (G-BUILD; the single lib delta). Harness md5 de40287e (MTP6_ARGDUMP + VERIFYMED + LIBMD5; FIRSTFLIP/IDREF/MARGQUANT per the leg (i) amendment).

## Verdict

**PASS on ARM 2 (MLX_ROCM_M4ROWEXACT=1, the mr3+pref row-exact vehicle): all 4 written gates met.** Not a KILL - the G1 diff classifies NEAR-TIE (first-flip margin 5.625 <= 10.5625), not the KILL class (>= ~21). ARM 1 (MLX_ROCM_M4PREF=1, the rows-msg 3-wave split) missed the cost sub-bar + the e2e bar; that COST gate stands recorded. The ladder is exhausted: rows-msg 3 (measured, miss) / 6 / 8 / 16 (3a A/B banked, w8 = the default winner) + M4ROWEXACT mr3 (measured, gate-satisfying). The mr3+pref arm is the c1restripe vehicle; the next move = the orchestrator ruling (bank/adopt the arm, or a named-gate refire).

The 4 written gates, both arms:

- **G1 (argmax-input bit-safety).** ARM 1: the R3 argdump chain (363 rows, c9f8e95b12dfde1e1cbbf1f8e4862ad7) is IDX-IDENTICAL to the corrected A reference R2b (363 rows, same chain md5; the recorded cmp face, 07:45Z: byte-identical idx files) - the stream-preserving gate applies (no FIRSTFLIP needed); the token stream is bit-identical across all 4 rounds (IDENT t4r=0 first_div=none, out_md5 = 2c60265daaafa7662380a1dbdc424dd2 = idref-A). ARM 2: the chain (371 rows, e5c34a8de900bc13bd0e74715e860d1f) differs from the reference; the stream shifts (IDENT t4r=479 first_div=1, deterministic among itself: out_md5 = 46bd34e7224bc8117d76a8e036407091 x4) - the FIRSTFLIP fallback applies: VMARGFIRSTFLIP pos=1 margin=5.625 top1=5.625 top2=0.000 flip_tok=295 ref_tok=311 -> 5.625 <= 10.5625 (0.5 x same-session A MARGIN_MED 21.125) = **NEAR-TIE class** -> the gate passes on the fallback clause.
- **D bar (>= 119/116/116).** ARM 1: 119/116/116 (== the banked A face, TPK 3.742). ARM 2: 123/120/119 (TPK 3.828, TOKS 490 vs 479) - acceptance restored ABOVE A. Both PASS.
- **Cost sub-bar (emitted VERIFYMED med_ige1 <= 67.74, the same-session A derived bar).** ARM 1: 71.05/71.63/71.55/71.59 (median 71.6; +4.0ms vs the A-vehicle class 66.6-67.8) - FAIL, the named gate. ARM 2: 65.09/66.00/65.90/65.84 (median 65.9; -1.8ms vs the bar) - PASS.
- **E2E clear-once median > 51.56 (the record).** ARM 1: 44.91/47.20/46.86/47.19, median 47.20 - FAIL. ARM 2: 49.16/51.64/51.78/51.64, median **51.64 > 51.56 - PASS by 0.08 t/s (0.16%)**. The margin is thin and sits in the GEN-wall run-to-run band (round 1 = 49.16); the stable faces = the VERIFYMED cost (65.9, 1.8ms clear) + the TPK (3.828 vs 3.742). The expected class (53.4-55.2, the 76-79% ceiling) is NOT reached; measured 51.64 = 73.5% of the 70.21 decode anchor - the fast-mode adoption class (51.50), above the banked A face (49.55).

## Build gate (VR1 / Leg-E) - PASS

- Lib md5 c30f84d4e66ac949e14e0723c78fcdd9 differs from every ancestor (f6f88d235999 = A, 3f35995cdff3 = the wrong-tree first attempt, 54641a5b3f43 = C2, a1ef34aa = C1b, cbf8c882, 394d0529).
- RELINK2 ledger line explicit: `RELINK2 md5=c30f84d4e66ac949e14e0723c78fcdd9 md52=c30f84d4e66ac949e14e0723c78fcdd9 byte-exact` (C1RST-BUILD-LEDGER 07:11:56Z; BUILD1-RC=0, BUILD2-RC=0); both build logs preserved (c1rst-build.log.build1 56KB + c1rst-build.log.build2 59KB, the t34XX-p4096-prereg results dir).
- Quantized-object nuke (mmq.o + mmq-host.o + qmm.o, the W37 D3 depfile class) + the full single-generation rebuild. Build-system bookkeeping (the CMakeFiles makefile + the hip_objs subdirs) was restored from the build.make object list after the v4 over-nuke - a build-system face, not a kernel face; zero source change beyond the v2 ARENASPLIT patch (the ::rocm qualifier + the _as_t0 hoist, 4 sites in qmm.hip).
- [t4*] = 0, repack = 0, hipFree = 0, per-call [das] = 0 in all 5 runs (R1/R2/R2b/R3/R4); the [das] scratch-cap init line = 1 per run (the T3322-W3111-DAS startup face: wq4 2GiB + xq81 256MiB caps, release=off).
- ARENASPLIT negative control: `ARENASPLIT unit=0 kind=arena_alloc bytes=2415919104 ms=0` (init scratch; ms=0 = no re-stage cost at i=0) + `ARENASPLIT unit=0 kind=rows_msg_no_arena bytes=0 ms=0` (the forced-print positive control) on the rows-msg runs (R2/R2b/R3); the R4 (mr3) run shows the arena_alloc line only - no rows-msg line, the band left rows-msg by the ARM 2 design. R1 (faces off) = 0 ARENASPLIT lines (the OFF control stamp).

## G0 (the lossless probe) - PASS

- R1 (new lib, all faces off, M4PREF=0): ALLTOKS md5 4d5ec3c0a0bc == the banked-A target - the printer lib is bit-identical to f6f88d23 at M4PREF=0, which makes the step-0 A-argdump reference on the printer lib valid (probe pair (i)).
- R2 (argdump on): ALLTOKS md5 == R1 - the dump-only delta is numeric-inert (probe pair (ii)).
- R2b (corrected reference: the face env armed to match the arm row structure - argdump + MTP6_D1POS=1 + MTP6_MARGIN=1): ALLTOKS md5 == R1 == 4d5ec3c0a0bc - the face env is numeric-inert on the rows-msg w8 route.
- VERIFYMED emitted live from R1 (3 lines: prewarm + rounds 1-2) - the cost face is now EMITTED (the C1a defect class closed).

## Stream face (the degenerate-loop class, the banked context)

- The banked A reference (idref-A.txt, 479 tokens, md5 2c60265d) is itself a degenerate loop: head 576 311 1405 295 1159 + period-3 [60124 295 1159]. R1/R2/R2b/R3 (the A-vehicle runs) all reproduce it byte-identical (4d5ec3c0a0bc x4) - the A reference is run-stable within the fence.
- The R4 (ARM 2) stream: head 576 295 846 78 351 11516 64 387 4793 72 + period-2 [272 21817], 490 tokens, deterministic rounds 1-4 (out_md5 46bd34e7 x4; ALLTOKS md5 e42af8b85e22).
- Classification per the FIRSTFLIP amendment (md5 876835b0): scope = positions <= first_div; the first decision flip is at pos 1 (295 vs 311), margin 5.625 = NEAR-TIE (<= 10.5625 = 0.5 x same-session A MARGIN_MED 21.125; the KILL class is >= ~21). The subsequent loop is the near-tie cascade class (the same face family as the C2 period-5 loop, the t4r-understatement leak - the loop length rides the t4r face: t4r=479).
- R4 VMARGFLIP n=128 INREF=125 FLIPn=125 ALLMARG_MED=26.375: the degenerate-identity face (every in-reference position flips -> the flip median == the all median, zero information - the FIX-3 vacuity stands; MINMARG 5.531 + the MARGQUANT p50 26.375 are the usable quantile faces).

## Ladder status + KILL check

- rows-msg WARPS_T: 3 = measured (the COST miss above); 6/8/16 = the 3a A/B banked (w8 = the default winner, the 1.0239x class) - the ladder is exhausted at w8-default + w3.
- M4ROWEXACT mr3+pref: measured = ARM 2 = the gate-satisfying arm.
- KILL condition (bit-safe logits not achievable within the existing kernel family): NOT met - the G1 diff classifies NEAR-TIE, not KILL; full chain bit-safety (the IDX-IDENTICAL face) IS achievable on the rows-msg route (ARM 1) at the COST miss. The vehicle family yields a gate-satisfying arm.

## Same-session context (the software-fix class, per the 12-03 05:4xZ standing order)

- The A-vehicle (rows-msg w8) same-session faces: cost 66.60-67.77 (R1 67.33; R2 67.23/67.77; R2b 66.60), e2e 47.19-50.01 (R1 50.01/47.19; R2b 47.43/49.65). The 51.56 record bar sits above the same-session same-protocol A-vehicle best (50.01) - the written path to the bar = the cost recovery + the TPK face, which ARM 2 delivers (65.9 + 3.828).
- Every gap in this lane is the software-fix class until measured otherwise (route/kernel/config framing throughout; the arch strings in file:line provenance are CONTEXT only, never a cause).

## Debt line (non-blocking, named)

1. Harness de40287e patch-scope bug: the depth-1 argdump call is nested under the MTP6_D1POS/MARGIN guard -> the R2 reference (235 rows, c69734a0, 0 depth-1 rows) is structurally incomplete vs the arm (363 rows); the R2b face-env reference is the standing workaround. The 1-line fix = hoist the depth-1 call out of the guard (the argdump should not depend on the D1POS face).
2. The r3-argdump clobber: the R4 fire script's env still pointed MTP6_ARGDUMP at the r3-argdump dir -> R4 truncated R3's idx/bin files. The persistent faces stand: the ARGDUMPCHAIN stamp in R3.log (rows=363 chain_md5=c9f8e95b) + the recorded IDX-IDENTICAL cmp face (07:45Z, both 363 lines, byte-identical).
3. The l3 (d3) argmax site is not instrumented: the dump covers 363/479 decisions (128 l0 + 119 l1 + 116 l2); the full-token proof = the IDENT t4r face (R3: t4r=0 x4). Optional follow-up = instrument the l3 site for the complete logit-level face.

## Check lines

- Persona-leak (tree + this card, the standing pattern set, git author fields exempt): 0 hits.
- Line-wrap (this .md, the repo detector scope): 0 wrapped lines.
