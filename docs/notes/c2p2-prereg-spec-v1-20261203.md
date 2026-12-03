# Candidate-2 pre-reg spec v1 - the bf16-staged band shape, phase-2 cached staging (franky, 2026-12-03, ordered by the W44 ruling, card NoUOTcvRYC-u)

Purpose: test the route-change fix for the numeric class on the M<=8 N=17408 band. Phase 2 = dequant w G64->bf16 CACHED (the existing staging LRU) + the standard bf16 GEMM on the staged weight, vs phase 1 = the in-kernel G64->bf16 dequant that ran as C2. Expectation (W43(6) ruling, banked): acceptance restored to the dequant-reference class; the verify win likely given back. The e2e bar = BEAT THE 51.56 RECORD (clear-once face) + the banked same-session A reference 49.55.

## Context bank (the faces this pre-reg stands on)

- W43(6) ruling: the band-only scope is ACCEPTANCE-COSTLY on the measured face; the numeric class is G1-safely fixable only by a ROUTE CHANGE; candidate 2 = the bf16-staged shape. The J-tile win rides the whole-population vehicle (the parked DP4A re-arm condition stands unchanged).
- Phase 1 terminal (what ran as C2, lib 54641a5b3f43): acceptance 117/92/91 < the banked bar 119/116/116 (the dequant-ref class is NOT acceptance-up on this face as measured through the in-kernel dequant); e2e 18.0 t/s (25.6% of the anchor, not the 76-79% class); identity 112/128 systematic (FLIPMARG_MED 22.375 > ALLMARG_MED 21.750); determinism 5698d87b55a3 x4; build gate clean.
- Owed tests (a-d) LANDED zero-GPU (card 015ab51a5df39c5ae2669b55), all ACCEPTED by the W44 ruling: (c) the R6 wq4/xq81 class = 0 calls on the M=4 verify face (the sole N=17408 shape is K=640, 640 % 256 = 128, outside the R6 gate; the sole K%256==0 shape N=5120 K=768 never enters the mmq route at M=4 without the dormant dp4a clause) - the verify-face numeric owner = the band wmma-dense class (16896 calls, 86.6% of the verify GEMM wall, median 2.7656 ms/call = the flagged 2.77); (d) the re-stage spike is band-specific (A: none, verify max 71-76 ms; B/C: 364-371 ms at i=0 EVERY round after every clear, excess ~305 ms = the -3.4% e2e face) with the banked confounder (B/C arena 8G vs A 2G + the repack printer silent, prints-nothing not absence).
- The (b) gate amendment (banked by the W44 ruling): post-divergence content mismatches read as full-margin flips and t4r=0 is unreachable for stream-shifting repairs, so for ROUTE-CHANGE arms the discriminator is the FIRST-FLIP margin (the top-2 l0 gap at the LCP+1 / first_div position), not the aggregate FLIPMARG_MED class (degenerate on C1b: 20.625 = 20.625; above-median on C2: 22.375 > 21.750).

## Vehicle (the file:line delta vs the phase-1 crossover that ran as C2)

Site of record: the vehicle tree qmm.hip (fm27b-build @ c2cbef3; the line numbers below are that tree).

- Phase 1 (the baseline that ran as C2): the C2BAND clause at qmm.hip:3832-3843 (env MLX_ROCM_MMQ_C2BAND=1, default off) routes M in (3,8] with N==17408 out of the R6 dispatch (the !c2band exclusion at qmm.hip:3844) and into the qmm_wmma_dense_kernel launch at qmm.hip:3856-3884 (in-kernel G64->bf16 dequant per call, no staging, no cache).
- Phase 2 delta 1 (routing): extend should_use_dequant_gemm_path (qmm.hip:913-954) with an env-gated band clause inserted before the final return false (qmm.hip:953): if (c2p2_band_env && N == 17408 && M > 3 && M <= 8) return true; where c2p2_band_env = a static getenv block on MLX_ROCM_MMQ_C2P2 (default off = bit-inert, modeled on the c2band_env block at qmm.hip:3832-3835). The decode-early clause at qmm.hip:951 (N >= 8192 && K >= 2048 -> M >= max(8, threshold-4)) misses the band (K=640 < 2048), which is why the explicit band clause is owed.
- Phase 2 delta 2 (cache arming, env only): the staging cache defaults = 256 entries / 1GB (qmm.hip:1002-1025, MLX_ROCM_QMM_DEQUANT_CACHE_SIZE / MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES). Band staging budget: one bf16 staged matrix = 17408 x 640 x 2B ~= 22.3MB; the distinct band weight set <= 64 layers x 2 matrices ~= 128 x 22.3MB ~= 2.9GB worst case, so the arm env sets MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=4G with the default capacity 256 (the 1GB default would thrash the band set).
- Phase 2 delta 3 (none): the staging block (the DequantCache LRU, qmm.hip:3930-4065; affine_dequantize on miss at qmm.hip:3988-3995) and the GEMM leg (dequant_rocblas_gemm, qmm.hip:1327+: hipBLASLt bf16 with dt_hint=2 first, rocBLAS fallback on exception) are EXISTING code - phase 2 is a routing + arming delta, not a new kernel.

## First check (zero-GPU, file:line): the gfx1201 hipBLASLt bf16 cap

- The gate: qmm.hip:3887 (x.dtype() != bfloat16 || rocm::hipblaslt_bf16_ok(d.hip_device())) - the dequant path is entered for bf16 activations only when the device bf16 GEMM cap is OK.
- The cap: rocm::hipblaslt_bf16_ok = gemm_caps(device).bf16 (hipblaslt_gemm.cpp:1075-1077); the probe = probe_gemm_combo(handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F) at hipblaslt_gemm.cpp:219-259, which prints the [hipBLASLt caps] device N (arch): bf16=... line at first query.
- Banked evidence (L3e 3b, the CLOUDY 12-01 ruling; the 3b/3b2 fault terminals): this box (gfx1201, AMD Radeon AI PRO R9700) reports bf16=0 (the missing Tensile library); all three dequant configs faulted cache-size-independent; the rocBLAS/Tensile fallback is the banked missing-large-tile fault class on this arch (the dequant_rocblas_gemm comment at qmm.hip:1355-1358).
- RESULT (the file:line check): THE CAP MISSES the M<=8 N=17408 K=640 shape class. bf16=0 is device-wide and shape-independent, so the phase-2 GEMM leg (hipBLASLt bf16; the rocBLAS fallback is the fault class) is inoperable for bf16 x on this box as banked.
- Fallback path named (per the order): PHASE-1 CROSSEND-ONLY - MLX_ROCM_MMQ_C2BAND=1 keeps the band on the wmma-dense in-kernel dequant (the measured C2 face: acceptance 117/92/91, e2e 18.0 t/s, identity 112/128 systematic = the known FAIL).
- Go/no-go re-probe (zero-GPU, before any GPU leg): the [hipBLASLt caps] stderr line at device init via a cap-probe host binary (links libmlx, device init only, no model, no decode). If bf16=1 (the Tensile/hipBLASLt surface changed since L3e 3b) the phase-2 vehicle runs with the full gate. If bf16=0 the arm runs as the phase-1 fallback and the pre-reg terminates FAIL per the decision rule (the value of the pre-reg then = the recorded cap face + the (d) printer arming + the fallback baseline, all banked for the next vehicle iteration).

## Gates (the amended identity per the W44 ruling)

1. FIRST-FLIP margin (the amended discriminator): the top-2 l0 gap at the first_div position, emitted by the VMARGFIRSTFLIP one-line harness addition (armed; the diff below). Pre-named threshold, fixed before any fire: the near-tie class = margin <= 23.750 (the sm4 face [23.500/23.750, n=32] upper bound; the A-base MARGIN MED 21.125 = the class center). SUCCESS = the first-flip margin <= 23.750. KILL = the first-flip margin > 23.750 (the systematic class, the C1b degenerate-equal / C2 above-median pattern).
2. IDREF vs A: MTP6_IDREF = the banked idref-A.txt (ref md5 2c60265daaafa7662380a1dbdc424dd2, n=479); the IDENT line ref_md5 MUST equal it. t4r=0 is NOT the gate for a route-change arm (the banked face-semantics finding: unreachable for stream-shifting repairs) - the identity gate = the first-flip class + the first_div position + the deterministic per-round stream (the out_md5 stability across rounds 1-4).
3. D1/D2/D3 absolute vs the banked bar: D1ACC/D2ACC/D3ACC >= 119/116/116 (the banked A re-run faces; per the order the bar is the banked face, not the box minute - no A re-run owed).
4. E2e under CLEAR-ONCE: the t/s med BEATS 51.56 (the record bar); the same-session A reference = the banked 49.55 face (the arm-vs-A delta is reported against it).
5. Cost sub-bar: the i>=1 verify median <= 67.53 (the A face). The i=0 re-stage face is reported SEPARATELY and is out of the e2e face (the v1.1 binding ruling stands; the (d) printer arming makes the i=0 split direct).
6. VR1 / Leg-E build gate: the arm lib md5 DIFFERS FROM EVERY ANCESTOR (f6f88d23, cbf8c882, 394d0529, 54641a5b3f43 the phase-1 C2 lib, a1ef34aa the C1b lib); [t4*]=0 (no t4-line debt); double-relink determinism (rebuild twice, byte-exact, the G-BUILD chain).
7. The (d) printer arming (the confounder close): extend the w1probe dequant-line gate (qmm.hip:3963, currently N==64 && K==4096) to the band shape (N==17408 && K==640) under a new env MLX_ROCM_W1PROBE_BAND=1 (default off = bit-inert) + a forced-print positive control (at least one line at first use, i=0, so prints-nothing is never again the reading) + the per-unit arena-allocation-vs-repack-miss face at i=0 (the cache_hit count at qmm.hip:3930-3960 per band call, the first round only). This closes the banked B/C arena 8G vs A 2G + printer-0 confounder from the BUILD #4 spike face.

## The harness one-line addition (armed 2026-12-03, the (b) fallback named in the order)

The first-flip margin is NOT emittable from the preserved logs (the VMARGFLIP line is aggregate-only; the per-position margin is held in the _vmfill record, not printed). The addition (t3298-k2arm-gate.py, inside the existing VMARGFLIP emit block, guarded by the _vmfill non-empty check which is itself guarded by the loaded reference):

    _ff = next(
        ((p, t, m, r) for p, t, m, r in _vmflip
         if r is not None and t != r),
        None,
    )
    if _ff is not None:
        print(
            "VMARGFIRSTFLIP pos=%d margin=%.3f flip_tok=%d ref_tok=%d"
            % (_ff[0], _ff[1], _ff[2], _ff[3]),
            flush=True,
        )

The emitted pos = the stream index of the first decision-level flip = the IDENT first_div (the target decision at that step commits the stream token). Bit-inert when no reference is loaded. Armed state: t3298-k2arm-gate.py md5 c8e59a4d8cbff392ec38b015cf1a0b92 (backup .bak-w44-firstflip), py_compile OK. The C1b/C2 first-flip values are retro-owed by this addition at the next arm fire (the preserved-arm values cannot be recovered; the arm-specific values land with the cand-2 fire).

## Decision rule

- PASS = all gates 1-7 + the e2e clear-once face BEATS 51.56.
- FAIL = the systematic first-flip class (margin > 23.750) OR the cost miss (i>=1 verify median > 67.53) OR the acceptance miss (any of D1/D2/D3 < the banked 119/116/116) OR any build-gate debt (md5 ancestry / [t4*] / double-relink).
- First-check miss (the cap reports bf16=0 at the go/no-go re-probe) = the arm runs as the phase-1 fallback only and the pre-reg terminates FAIL (the recorded cap face + the fallback baseline + the printer arming stand as the banked value).
- The K-split (~86.5% class, G1-breaking by construction at the 16wf corner) = OUT of this pre-reg (the op-stance item, carried).

## Out of scope

The J-tile axis (closed at the fragment-16 floor, the phantom J=4 increment), the whole-population DP4A re-arm (the parked condition stands), the K-split stance (op), the memlock config stance (leg i), candidate 1 (the residual-corrected requant, its own pre-reg).

## Box + budget + sequence

helium GPU[0], my fence (gpu.lock.session + gpu.lock.0 + gpu.lock.1, the H5 class). Sequence: (0) the zero-GPU cap re-probe (the [hipBLASLt caps] line) -> (1) the build (the G-BUILD chain, ~10-20 min, the VR1 ledger + double-relink) -> (2) the arm fire (load + prewarm + 4 rounds, ~15-25 min). The A control is banked (no re-run owed unless the W44 wave says so). The W44 wave (t3856 code / t3857 strategy+confab / t3858 harness, xhigh, zero-GPU) verifies the P4096 FAIL close + the gate amendment + the dump arithmetic + the evidence chain; this pre-reg is independent of the wave verdicts (the FAIL is provisional until the wave lands, the cand-2 order stands either way).

## The C1a i>=1 verify-median one-liner (owed per the W44 ruling item 5)

From the preserved C1a.log CENSUS-TABLE faces (lib 0ee7483, the full-tail arm), the measured rounds 1-4 verify medians: 868.83 / 866.46 / 870.81 / 868.97 ms (cross-round median ~= 868.9 ms). The cost sub-bar (<= 67.53) is MISSED by ~12.9x. i=0 is not an outlier within this arm (the per-round max 915.53-933.89 ms sits inside the arm's own ~870-900 ms class), so the all-cycle median equals the i>=1 median to the emitted precision.
## W44-CODE notes (banked per the W44-STRATEGY ACCEPT, the redirect stands)

The PHASE-2 CAPS FACE = MOOT FOR THE c1restripe VEHICLE (it is the row-exact route on the A lib, not the hipBLASLt path) BUT banked for the op-stance arm (fire-despite-cap):

- The L3e face = bf16=0: the box's CURRENT bf16 face is stale (re-probe with the [hipBLASLt caps] line, not the 12-01 terminal).
- The cap-miss falls back SILENTLY to phase-1-only (no print at the cap-miss branch, qmm.hip:3887) - any future phase-2 pre-reg arms a cap-miss print so the fallback is a face, not an inference.
- Two phase-2-specific hazards found by the code angle (t3856): (1) hipBLASLt is force-DISABLED during stream capture (gemms/hipblaslt_gemm.cpp:1043-1059) - the captured decode path runs rocBLAS bf16 while the eager path runs hipBLASLt = TWO ENGINES ACROSS A ROUND BOUNDARY; (2) the GEMM algo is heuristic/state-dependent (not a fixed solution). Both are the software-fix class (the capture-state machine + the algo selection), per the op standing order 12-03 05:4xZ (no hardware framing; every gap = the software-fix class until measured otherwise; cross-box faces = CONTEXT only).
- Any future phase-2 pre-reg arms the [hipBLASLt caps] line + the FIRSTFLIP emitter (the wiring-proven amendment, harness class 876835b0/de40287e).

This spec (868d0588) stands PARKED with these notes. The op-stance question (fire despite the cap) is carried by the orchestrator.
