# WAVE-22 REVIEWER B (STRATEGY + MANDATORY CONFABULATION INTERROGATION) — L3b rows_msg STREAMING-KERNEL TERMINAL

2026-11-30. Zero-GPU read-only review from the bare mirror `/srv/fleetwork/mlx-rocm.git`.
Terminal of record: branch `t34XX-decode-gap-l3-rowsmsg-streaming`, bare head
`37a04f4f9d84cb3f06cf89ff56e0eec9db9962ca` (GH head `2d0a8de` = the same terminal minus
the exit-reflow commit — verified: the `2d0a8de..37a04f4` diff is line-join-only on the
card, content-neutral). Card read from the bare mirror:
`docs/notes/t34XX-l3-rowsmsg-streaming-card.md` (395 lines at 37a04f4). Both contracts
fetched and read verbatim (L3 contract `368de267`, continuation `ab3f9be9`). Cross-cards
read from the mirror: L2 terminal (`t34XX-l2-rowsmsg-code-fix-terminal-2026-11-29.md`),
A2 (`t34XX-a2-recipe-rebuild-2026-11-26.md`), D2 (`t34XX-d2-kfd-refire-2026-11-27.md`),
L1 census / L1b per-shape / next-leg-scope / scope-terminal, PF-1 prefill census
(`docs/pf1-prefill-census-card.md` @ `t34XX-prefill-parity-pf1-census` 098aacc),
w311 terminal commit message. Fix commit `aab450b` + dispatch diff read from the mirror.
Advisory noted, no action: `inflight_same_pr: t3676 (queued)` (brief-union only).

## TL;DR VERDICT

**PASS on the strategy angle. Confab interrogation result: SOUND, with 8 named gaps
(G-1..G-8) — none verdict-level.** The fix number is real and correctly bounded; the
exoneration claim is MEASURED (two independent in-leg controls); the artifact-anchor
attribution is two-legged (measured in-leg controls + the A2/B3/D2 precedent, which
covers THIS fault class verbatim, not by analogy). The terminal's strategy consequences
(K3 exclusion, no second streaming build, vehicle repair before any e2e claim,
launch-batching as the next named candidate) are all contract-pre-registered and
correctly fired. The e2e +5-10% band is NOT falsified but its center is
HYPOTHESIS-grade; the planning number to carry into the next leg is the DERIVED
+1.3..+4.2% class (43.0-44.3 t/s = 61.2-63.1% of the anchor). The line's 1.65x parity
stack holds and needs re-WEIGHTING, not re-ORDERING; the x-class framing sits on the
parity factor + the vehicle-repair leg as shared gate, not on any single in-flight
GEMM-shape brick. The 2add222-based rebuild class carries a SHARED-VEHICLE RISK into
the prefill line's fix legs (the census leg is clean and not exposed).

---

## 1. THE CLAIM STACK — "THE STREAMING KERNEL IS EXONERATED; THE FAULT IS ARTIFACT-ANCHORED TO THE 2add222-BASED REBUILD CLASS"

### 1.1 What is MEASURED in this leg (the confab-interrogation core)

The claim has two legs, and they have different evidentiary status:

**(a) Exoneration of the streaming kernel — MEASURED, two independent in-leg controls,
plus forensics.**
- Arm N (G1N): the same wheel 0c3d4eef, NO stream env, the L1b OFFICIAL invocation
  verbatim -> the same prewarm S0 fault 1/1 (47,541 [t4r] lines). This is the correct
  control for the stream-env/dispatch variable, and it is a genuine new measurement,
  not a reuse of the A2/D2 record.
- The d89 control on the CURRENT box (post pool->hydrogen switch): rc=0, 42.16 t/s,
  0 faults, 0 trace lines, alltoks prewarm e5e5802d + measured 272fc82b — the same-box,
  same-session wheel-class control that excludes box state.
- Forensics: the faulting kernel is `mul_mat_q<(ggml_type)12, 128, false, (ggml_prec)30,
  false>` = the mmq family on the MTP 4-bit draft-head stage4k path during prewarm —
  NOT the `qmv_rows_msg` kernel family (the streaming fix is `qmv_rows_msg_stream_kernel`,
  a different symbol; the dispatch diff in aab450b confirms the stream arm is a separate
  launch branch gated on the env). The faulting path is not the rows_msg dispatch,
  measured, not asserted.
- The in-window timeline is the tightest box-state exclusion in the record: fault at
  04:28:10Z (arm S attempt 1) -> d89 CLEAN 04:38:08Z -> fault 04:41Z (arm S mechanical
  re-fire) -> fault 04:43Z (arm N), all on the same card, same hour, same box state.
  Box state is discriminated out within the hour, by the wheel variable alone.

**VERDICT on (a): the exoneration is SOUND and better-measured than the A2 or D2
rulings each were at their moment.**

**(b) Artifact-anchor attribution to the 2add222-based rebuild class — TWO-LEGGED:
measured in-leg + inferred from precedent. The precedent covers THIS fault class
verbatim; the leg adds two new controls and one new measured differentiator.**
- Measured in-leg: the forensics signature is field-for-field identical to A2/D2
  (same kernel template, grid [128,640,1], workgroup [32,8,1], private_seg 304,
  group_seg 57856, prewarm stage, S0 class, before any measured round). This is not an
  analogous fault — it is the same fault class, the [cfgq4k] M=512 N=10240 K=5120
  draft-head fill shape of the A2/D2 record (nbytes=57856 = group_seg 57856).
- Measured in-leg (NEW, and the strongest new evidence): the [t4r] prewarm tree-state
  delta — the new wheel's prewarm executes a 47-49k-line [t4r] per-launch trace path
  during which the fault fires; the d89 wheel's prewarm on the same box, same protocol,
  executes 0 such lines and is clean. The 2add222-based lib literally runs a prewarm
  code path the clean-class lib does not run at all. This is a measured behavioral
  differentiator of the tree state, not an appeal to precedent.
- Inferred from precedent (carried, not re-controlled, in this leg): the class-level
  owner. The record: S0 (3559: fresh 2add222 + mmq d6f365fc) 2/2, step-A (3564: 2add222
  + mmq 3883b4f5) 3/3, A2 (2add222 + mmq 3883b4f5 + kqfg ed585d1d) 1/1, D2 (284aea1
  re-fire on the kfd-RELOADED card) 1/1 = 7/7 verbatim across FOUR distinct
  2add222-based build states; L3b adds S x2 (incl. mechanical re-fire) + N x1 = 3 more
  (the 5th distinct build state, fresh 2add222 + the aab450b streaming code). Full
  record now 10/10 verbatim across FIVE build states, d89 artifact clean (11-21, 11-26,
  and now 11-30 on the current box), W3.1.1-based rebuilds clean-prewarm (db01952c
  from 20cf80d: G1 canary PASS, zero faults; t3368 2d68ac6e: clean, ran the same MTP
  prewarm protocol 4+ times in the PF-1 census this morning, 05:30-05:37Z, after the
  L3b fault window). The B3 terminal's owner ruling ("the unrecorded recipe/build-state
  residual, the 265055a class, owner-not-named") stands; the mirror confirms
  2add222's own commit message: "t3298: driver-pool trim in clear_cache (PR #44
  mirror, **on 265055a tree state**)" — and the as-built recon on record: 265055a is
  not resolvable (dead object). The 2add222-based class is the faulting class by
  construction.

**VERDICT on (b): the attribution is MEASURED to the level of {box, stream env,
wheel-class, tree-state behavior} and INFERRED only at the level of the specific
unnamed owner (the 265055a residual content). That inference is exactly what the
precedent establishes, and the A2/B3 precedent covers THIS fault class (it IS this
fault class), so the card is NOT reusing a prior ruling without new controls — it adds
two (arm N, d89 current-box) plus the [t4r] differentiator. The remaining gap is the
owner's NAME, which the card correctly books as owed (item 2: the S0 root-cause).**

### 1.2 Named gaps (the confab ledger)

- **G-1 (citation confab, minor):** card §7 says "the owner axis = the
  kqfg-definition/LD_PRELOAD class per the A2 terminal". The A2 terminal ruled the
  OPPOSITE on that axis: A2 carried the kqfg definition natively (kqfg_ab_gemm T,
  canary T, zero dangling U) with NO LD_PRELOAD and STILL faulted verbatim, so "the
  kqfg-definition/LD_PRELOAD class is therefore **not the owner**; the owner is the
  unrecorded recipe/build-state residual (the 265055a class)". The card's own §1 G1
  bullet states the A2 terminal correctly ("B3 artifact-anchor, the 11-21 state does
  not byte-reproduce from the 2add222 git tree"). §7's wording reuses the A2 SPEC's
  pre-registered branch language ("A2 CLEAN -> owner = the kqfg class") as if it were
  the A2 TERMINAL ruling. No verdict impact; the wording should be corrected in the
  next card. This is the one true mis-quote in the claim stack.
- **G-2 (headline face conflation, ~1pp):** "-6.3% (inside the contract's own +5-10%
  prediction band)" conflates three faces. (i) The contract's +5-10% band is the E2E
  t/s band (44.6-46.7 t/s), explicitly labeled DERIVED in the contract ("Expected
  upside (DERIVED, labeled — never quote as a result)"); -6.3% is the ISOLATED
  per-shape face. (ii) The -6.3% is the IN-WHEEL A/B (arm A = new-wheel base 161.2 us).
  The new-wheel base arm is itself +1.0-1.3% ABOVE the d89 baseline (161.2 vs 159.4
  census FACE-A / 159.9 leg-1 run-3 sustained) — the tree-state residual showing up as
  a small base-arm drift on the isolated face. The D89-RELATIVE streaming gain is
  151.1 vs 159.4/159.9 = **-5.2%..-5.7%**, not -6.3%. The in-wheel A/B is the
  methodologically correct A/B and the card states it ("same session, new wheel
  0c3d4eef"), but the headline fix number overstates the d89-relative gain by
  ~0.6-1.1pp and the band reference is a face mismatch. The class verdict is unchanged
  (still inside the contract's 16.6% isolated bubble cap; still positive; the hoist
  arm H 166.6 us reproduces L2's pass-2 hoist 166.4 us cross-wheel — the hoist face is
  stable across wheels, the base face drifted, which is itself a fingerprint of the
  tree-state residual).
- **G-3 (loose number):** "the roof drops 15.6% faster than the wall" is not exactly
  re-derivable from the stated numbers (roof +11.6% absolute from 2.616 -> 2.92 GHz;
  the achieved GFMA wall is flat to -0.3%; the roof-% moves 83.5 -> 74.5 = -9.0pp).
  The directional claim (clock-invariant component = the HBM stream + overlap gap =
  the streaming design target) holds; the 15.6% figure should be corrected or
  footnoted to its derivation.
- **G-4 (0.3pp internal inconsistency):** §1 cites the WAVE-21 band reproduction as
  "83.8% at 2.616 GHz"; §3 cites "83.5%" for the same face (159.4 us -> 83.49%;
  83.8% would require ~158.8 us, which is not the recorded number). Both are inside
  the 82.2-84.2 band; the card should cite one.
- **G-5 (independence count):** "arm S 2/2 (attempt 1 + the mechanical re-fire)" —
  the mechanical re-fire is a determinism confirmation, not an independent control.
  The leg's independent fault evidence is S x1 + N x1 (both 1/1), with the re-fire as
  corroboration. The card is transparent about this; the durability record should read
  10/10 fires across 5 build states with the re-fire counted as a fire, not a control.
- **G-6 (owed-item prior, the strategy-level gap — see §3.3):** owed (1) "a d89-
  equivalent rebuild carrying the A2-named state (kqfg ed585d1d + W3.1.1 mmq 3883b4f5
  + the 11-21 toolchain state)" is, as specified, the A2 RECIPE (fresh 2add222 clone +
  the two named overrides) — and the A2 terminal IS that recipe, faulting 1/1. As
  written, owed (1) is an 11th-fire A2 re-fire with a 10/10 fault prior. The
  clean-prewarm prior sits on the W3.1.1-BASED rebuild class (db01952c from 20cf80d,
  G1 canary PASS, zero faults; the mirror confirms 20cf80d/a101c8b9 = the W3.1.1-era
  tree states, and 2add222 predates W3.1.1 by a day). The w311 SLOW-class (30.88 t/s)
  is the named risk on the W3.1.1-based path. See §3.3 for the corrected owed spec.
- **G-7 (positive finding — the RCA handle the card misses):** the [t4r] 47-49k-line
  prewarm trace delta (new wheel) vs 0 lines (d89, same protocol, same box) is the
  most specific NAMED handle on the 265055a residual in the whole record — a
  measurable tree-state behavioral differentiator that co-varies exactly with the
  fault class (present in all five faulting build states' traces per the A2/D2
  fingerprints; absent in the clean class). The RCA leg (owed 2) should take the [t4r]
  trace axis as its FIRST probe: gate the trace (compile flag/env), re-run the prewarm
  canary — fault persists with 0 trace lines -> the trace state is exonerated as owner;
  fault clears -> the trace state IS the owner (or at least the discriminating
  variable). Either branch names the owner; the B3 "owner-not-named" terminal becomes
  resolvable with one controlled re-fire.
- **G-8 (class-label stretch, 0.5pp):** the d89 control 42.16 t/s is labeled "the
  banked 42.41-42.45 class = 60.4% of the 70.21 anchor". Strictly 42.16 = 59.9% of
  the anchor and sits 0.25 t/s below the 42.41 class floor; it is inside the
  run-to-run span of record (41.26-42.58 across the L1/L1b/L2 sessions; the L2 arms'
  own span was 0.16 t/s). The class label is a stretch, the control value stands.

### 1.3 The standing rule check

The rule: an absurd resource-level number (a deterministic HSA memory fault at
prewarm S0, before any measured round) means something is fucked in the SOFTWARE. The
terminal applies it correctly: the fault is deterministic (3/3 on the new wheel),
pre-measured-round, and the leg identifies a software owner axis (the 2add222-based
rebuild class / 265055a residual) with the box EXCLUDED by a same-hour in-window
control and the stream env EXCLUDED by arm N. No platform/hardware framing appears in
the verdict (the DPM reporting lag is booked as a named measurement artifact, §5 scope
guard honored). The rule is satisfied; the owner is class-identified but
not-yet-named — which is exactly what the owed RCA books.

---

## 2. THE E2E EXPECTATION RECONCILIATION (the load-bearing number for the op)

### 2.1 The on-record decomposition (verified against the contract)

The contract's in-context op decomposition (WAVE-21 code, of record): 236.1 us/op
wrapped = 146.0 us FMA roof @ 2385-median sclk + 76.8 us HBM stream + 13.3 us sync
residual (sums exactly; the 146.0 us re-derives from the 1024-FMA/clk yardstick at
2.385 GHz: 356.5e6 FMA / 2442e9 = 146.0 us). The contract's DERIVED expected upside:
+5-10% e2e = 44.6-46.7 t/s = 63.5-66.5% of the anchor, with the on-record
decomposition "+2.3% clock-only to +10.7% full-overlap + 3.4 GHz boost; center ~45.4
t/s = 64.7% (= the code angle's ~7% wall = ~33% of the op = the 76.8 us HBM stream
component)". The isolated bubble cap = 16.6% of the isolated face (re-derived:
159.4 us isolated - 133.1 us FMA roof @ 2.616 GHz = 26.3 us = 16.5-16.6% of 159.4).

### 2.2 The measured isolated face vs the band

- MEASURED (isolated, new wheel, same session, committed 2.92 GHz window): arm A 161.2
  us -> arm S 151.1 us = -10.1 us = -6.3% in-wheel A/B (G-2: d89-relative -5.2..-5.7%).
  As a fraction of the isolated bubble cap (16.6% = ~26.5 us at the d89 baseline):
  the streaming arm captures ~38% of the isolated bubble (10.1/26.5). Roofline:
  73.9% -> 78.9% theoretical (+5.0pp), 85.4% -> 91.1% capacity (+5.7pp) — verified
  against the stated 2990.7/2590 GFMA/s yardsticks (1024 FMA/clk = 32 CU x 16 x 2;
  2211.6 = 356.5e6/161.2us; 2359.4 = 356.5e6/151.1us; both exact).
- MEASURED (controls): hoist arm H 166.6 us = +3.4% in-wheel (L2 flat class
  reproduced; cross-wheel 166.6 vs L2 pass-2 166.4 = the hoist face is wheel-stable).
  Row-exact contract HOLDS IN THE BUILD: MAXDIFF-VS-DEQUANT 1.504533 + ROW0-PARITY
  0.000488 bit-identical across all four arms = the d89 census values verbatim. M=1
  parity ref 55.9 us.
- MEASURED (clock axis, the F2 mechanism): the isolated SUSTAINED face (12 s
  continuous load, the leg's own best proxy for a sustained in-context state) commits
  sclk 2913-2926 MHz — NOT the 3.157-3.2 GHz class (that is the pure-FMA capacity
  probe face, 3282-3319 MHz). The shape does not push DPM to the boost class even
  under sustained load. The clock-axis component of the band therefore has NO
  measured support in-leg for this shape; it remains HYPOTHESIS in-context.

### 2.3 The honest e2e expectation to carry into the next leg (labeled)

- **MEASURED:** isolated -6.3% in-wheel (d89-relative -5.2..-5.7%) at the fixed
  committed 2.92 GHz window; +5.0pp roofline efficiency; row-exact holds bit-identical
  in the build. This is a shape-class number. It is NOT the e2e face.
- **DERIVED (the planning class), fixed clock, in-context:** +1.3% (naive floor: the
  in-context per-op gain = the isolated 10.1 us x 128 ops/step = 1.29 ms/step against
  the step wall; 1.29/85.4-89.6 ms = 1.4-1.5% wall -> +1.3% tps on the 21.1%-share
  convention) to +4.2% (capture-rate scaling: the measured ~38% capture of the
  isolated bubble applied to the larger L2-cold in-context HBM stream component 76.8
  us = ~29.5 us/op -> 3.78 ms/step -> 4.2% of the official step wall) = **43.0-44.3
  t/s = 61.2-63.1% of the 70.21 anchor**. The wall-face convention (official 85.4-
  89.6 ms vs the instrumented 141.7-143.1 ms the 21.1% share uses) is itself a labeled
  ambiguity inherited from the sync-boundary mechanism (scope doc: transfer by share,
  DERIVED). The naive floor and the capture-rate upper differ by exactly the L2-hot
  vs L2-cold regime difference — the isolated microbench (72% L2 hit, L2 of record)
  UNDER-measures the overlap target, so the floor is conservative and the upper is the
  better planning number.
- **HYPOTHESIS (the upper envelope):** the contract's +5-10% band (44.6-46.7 t/s =
  63.5-66.5%) is NOT falsified — the e2e face is BLOCKED by the G1 fault, not failed.
  But its center (~45.4 = 64.7%) requires ~65-100% capture of the in-context HBM
  component AND/OR the DPM clock axis (F2), and the clock axis just lost its only
  in-leg proxy (the sustained isolated run commits 2.92, not 3.2). Carry the band as a
  conditional envelope, NOT as the planning number.
- **K1 pre-registered outcome (the decision the next leg inherits):** K1 fires when
  the in-context wall stays >180 us OR t/s <45. In the DERIVED class the post-fix
  in-context op wall is 236.1 - 10.1 = 226.0 us (naive) to 236.1 - 29.5 = 206.6 us
  (capture-rate) — BOTH >180 — and 43.0-44.3 t/s is BOTH <45. K1 FIRES IN THE
  DERIVED CLASS: the pre-registered routing (launch-batching as the next named
  e2e candidate, no second streaming build) is the EXPECTED outcome even before the
  e2e face is measured. K1 passes only if the e2e lands in the HYPOTHESIS upper
  (full ~76.8 us capture -> ~159 us op wall, and >=45 t/s -> needs ~87% capture + the
  clock axis). The streaming leg's banked value is therefore the G2-class bounded
  bubble fix (validated, row-exact, code-credible) + the drop-in code for the next
  build — not a standalone e2e win. The terminal's treatment of K1 ("NOT EVALUATED on
  its own face") is correct on its face; this section is the strategy-side
  pre-evaluation the op needs.

**Answer to the reconciliation question:** the +5-10% band is no longer the defensible
planning number — the clock axis (its lower-bound component, "+2.3% clock-only") is
unmeasured and the in-leg sustained proxy argues against it for this shape, and the
measured isolated face is the lower-bound regime. Revise the carried expectation to
the DERIVED 43.0-44.3 t/s (61.2-63.1% of anchor) planning class, keep +5-10% as the
labeled HYPOTHESIS upper envelope, and book the K1-fire routing (launch-batching) as
the expected next e2e candidate.

---

## 3. THE LINE STRATEGY

### 3.1 Does the 1.65x parity stack still hold?

Yes — as accounting it holds, and the measured face SHARPENS it. The stack:
streaming -> launch-batching (613 ops/step) -> remaining census shapes -> the
AR-path parity sub-gap (18.66 vs 29.98 = 62.2%). The measured terminal bounds brick
#1: isolated -6.3% (in-wheel) / +1.3..+4.2% e2e DERIVED. The contract's own ranking
puts launch-batching at +2-4% (43.3-44.2 t/s) and the census-shape bricks are
per-shape bounded (the other M=4 rows are mr3-site shapes at 0.22-0.41x the HBM floor
— memory-bound class with their own kernel lever, each a fraction of a fraction of
the wall). Stack arithmetic, top cases: 42.45 x 1.042 (streaming DERIVED upper) x
1.04 (LB upper) x 1.03 (census-shape class) = ~47.3 t/s = 67.4% of the anchor. The
GEMM-shape bricks close at most ~10-15% of the line; the residual to 70.21 is still
x1.48 (from the top case) to x1.65 (from the standing 42.45). The parity factor is
real and line-wide: the MTP face sits at 60.4% of its same-engine anchor AND the
plain-AR face (G3 of the L1 census: 18.66 t/s) sits at 62.2% of its same-engine
anchor (29.98) — the same x1.6-class same-engine gap on both paths (MTP 2.26x the AR
face, on-record). The 18.66 vs 29.98 "AR-path parity sub-gap" is not a separate small
gap — it is the parity factor measured on the AR face. The stack's fourth item is
where the x-class weight lives.

### 3.2 Re-ORDERED or re-WEIGHTED?

Re-weighted, not re-ordered. Nothing the terminal measured forces a reorder: the
streaming leg is terminal (the contract binds NO second streaming build in this leg;
the owed rebuild carries the banked code as a drop-in, which is the vehicle-repair
leg, not a second streaming-design build), launch-batching is the contract-ranked
next e2e candidate and K1's pre-registered routing points at it, and the census-shape
and mechanism classes follow. The measured -6.3% + the G1-blocked e2e change the
WEIGHTS (streaming brick: from "the fix" to "a bounded single-digit brick, e2e face
unbanked") and the PRECONDITION (every downstream e2e claim on a new wheel is blocked
on the vehicle repair — K3 has now fired twice in the record on rebuild wheels, and
the 10/10 prior means it would fire again on any fresh 2add222 build).

### 3.3 The x-class framing — which in-flight fix carries it

Per the op's standing expectation (fixes framed as x-class moves vs the anchor, not
single-digit chases): **no single in-flight GEMM-shape brick on the decode line carries
the x-class framing right now.** Streaming is measured bounded (+1.3..+4.2% DERIVED);
launch-batching is contract-ranked at +2-4% (single-digit); the census-shape bricks
are per-shape bounded. The x-class framing sits on:
1. **The vehicle-repair leg (owed, in flight as the named next leg)** — not a % move
   itself, but the shared G1 gate for EVERY downstream e2e claim (streaming G3+INSTR,
   launch-batching, and the prefill fix legs — §4). Its x-class role is gate-removal
   for the x1.65 close: at the 10/10 fault prior on the 2add222 class, every future
   new-wheel e2e number on either line is blocked until this leg resolves. Its RCA arm
   (owed 2, with the [t4r] first probe per G-7) is the only path to naming the owner.
2. **The parity factor itself (x1.65 / x1.6)** — the mechanism class (the scope doc's
   G4 mechanism A/B: the MTP draft overhead 11.23 ms/step = ~8% of the wall + TPK
   headroom; the host-side residual 15.4% upper bound; per-byte pipeline throughput +
   glue). This is the next x-class BRICK after the GEMM-shape bricks, and the 18.66
   vs 29.98 face is its on-record measurement.
The framing to carry: the decode line is a x1.65 parity close currently at 60.4% of
the anchor; the in-flight bricks are single-digit components of it; the next
x-class-framed leg is the mechanism class (draft pipeline / AR-path parity), preceded
by the vehicle-repair gate leg.

**Corrected owed spec (for the next leg's contract, per G-6):** owed (1) as written
is the A2 recipe re-fire (fresh 2add222 + the two named overrides; A2 faulted 1/1 on
exactly that recipe). The higher-prior d89-equivalent path is a rebuild on the
CLEAN-CLASS tree base — the W3.1.1-era state (20cf80d / a101c8b9; the db01952c
precedent prewarms clean, 11-27) + the A2-named state + the banked streaming drop-in,
in the original proven container state — with the w311 SLOW-class (30.88 t/s) named
as the risk on that path (a G2 speed-class check belongs in its gate: canary 272fc82b
3/3 AND 42-class t/s, not canary alone). Pre-register both branches: (1a) W3.1.1-base
rebuild -> canary PASS + 42-class = G1 unblocked, streaming G3+INSTR faces land;
(1b) canary FAULT (or SLOW-class) = the RCA leg (owed 2) owns, starting from the [t4r]
trace probe (G-7), and no further 2add222-base rebuild is scheduled without an RCA
input. The contract tail "NO second build on the streaming design in this leg" is
honored either way (one vehicle build, canary-first, streaming code as drop-in).

---

## 4. THE VEHICLE CROSS-CHECK — THE PREFILL LINE (PF-1, SIBLING CARD)

### 4.1 The census leg (in flight) — NOT exposed

The PF-1 census (card @ 098aacc, ran 05:30-05:37Z, AFTER the L3b fault window) is a
NO-BUILD leg on existing wheels: the t3368 record wheel (2d68ac6e, the W3.1.1-era
"stream-311 mr3" build) + the d89-bare arm, both through the full T3298 MTP prewarm
protocol (T3298_PREWARM=1, MLX_MTP=4, MTP_4BIT=1, MTP6_DRAFT_HEAD=bf16 — the same
protocol in which the S0 class fires). Result: G1 PASS, 0 faults, record face 381.9
median reproduced (banked 385.1 class), plus 3+ more clean MTP-prewarm protocol runs
on the current box in the same hour-class as the L3b faults. The census leg is clean
because its wheels are clean-class (W3.1.1-era / the d89 artifact) — it neither
confirms nor extends the 2add222 attribution, but it re-confirms the current-box
clean state one more time (four clean prewarm runs vs three new-wheel faults, same
box, same day).

### 4.2 The prefill fix legs (future builds) — SHARED-VEHICLE RISK: YES, named and bounded

The PF-1 named fix stack #1 (mmq_q4k_g64 deep-M GEMM efficiency: 83.3% of the prefill
wall is the mmq Q4_K GEMM class; fix #1 addresses 51.4% of it, 381 -> ~765 t/s = 2.0x
— the x-class lever of the prefill line) touches `mmq/mmq.cuh` + the R6 recipe
constants + the qmm.hip dispatch — **the same kernel family as the S0 fault**
(mul_mat_q Q4_K (ggml_prec)30 IS the mmq family, the prewarm draft-head fill shape
M=512 N=10240 K=5120). Any prefill fix leg that builds from a fresh 2add222 base (the
recipe S0/step-A/A2/D2/L3b all used — the lane's default rebuild path, now ledgered
with the 8 env-gap fixes) inherits the 10/10 S0 prewarm fault prior, and its G1 canary
(the same MTP prewarm protocol, now a MANDATORY pre-registered gate per the L2
candidate-4 pattern) would deterministically block the prefill e2e faces exactly as it
blocked the decode e2e faces this leg. The risk is real, shared (same vendor tree
base, same recipe, same box, same prewarm protocol), and lands precisely at the
prefill FIX legs, not the census.

Controls to pre-register in the prefill fix contracts:
1. **Vehicle base = the clean class**: ride the W3.1.1-era base (20cf80d/a101c8b9
   lineage; the t3368 record wheel is that class and ran clean this morning) or the
   repaired d89-equivalent vehicle from the decode line's owed leg — NOT a fresh
   2add222 clone. The vehicle repair is therefore a SHARED-VEHICLE ASSET of both
   lines: repair once (clean prewarm + 42-class behavior + named owner if RCA), and
   both lines' fix legs inherit the G1-passing vehicle. Scope the owed leg as
   line-shared, not decode-only.
2. **G1 canary pre-registered before any e2e claim** (the L2 candidate-4 pattern,
   now twice demonstrated as load-bearing: it caught the w311b SLOW class and it
   caught this leg's S0 class before any G3 number was banked).
3. **Reuse the ledgered build recipe** (mlx72l3 mirror + the 8 root-caused env-gap
   fixes + the bld0 flag set, MAKE_RC=0 on record) — a shared-vehicle asset the
   prefill legs should not re-fight.
4. **The [t4r] trace check on any new prefill wheel** (G-7): 0 trace lines = the
   clean-class signature; 47-49k lines before the canary = the fault class, abort
   before the e2e window.

### 4.3 Scope-5 guard (applied)

The 2.92 GHz committed window and the DPM state reporting lag (sysfs level-1 lagging
the actual boost; the face's time-invariance 159.1-159.9 us across the 2.6-3.3 GHz
class is the evidence) are a MEASUREMENT STATE to interrogate — the terminal
handles them correctly (P2 per-round clock faces, the committed-window citation, the
lag named as artifact). No hardware/buy/pause conclusion is licensed from the DPM
state anywhere in the card or this report: the clock axis is a software/telemetry
lever (characterize in-window; the F2 mechanism is HYPOTHESIS until measured
in-context), and every lever in scope is software-fix class. The prefill line
inherits the same guard: its clock faces (census compute-median 2864-3231 MHz, the
41 MHz inter-round dips) are measurement state, not box defect.

---

## 5. VERDICT

**STRATEGY ANGLE: PASS.** The terminal's strategy consequences are all correct and
contract-pre-registered: K3 fired and the new-wheel arms are excluded from the e2e
ranking (the d89 baseline face stands as the line number, 42.45-class = 60.4% of the
anchor — K3 is what keeps that number honest); the fix number is banked as the G2
face (MEASURED, row-exact holds in the build, inside the 16.6% isolated bubble cap);
NO second streaming build in the leg (the contract tail binds, and the owed rebuild
is a vehicle leg carrying the banked code, not a second streaming-design A/B); the
next named e2e candidate is launch-batching per the K1 pre-registration — and this
review's §2.3 shows K1 FIRES IN THE DERIVED CLASS, so that routing is the expected
outcome, not a contingent one; the box discipline, salvage discipline (the T22
countermeasure held: a 3h07m mechanical death orphaned nothing), and the one-build
accounting are all of record. The line strategy: the 1.65x parity stack holds,
re-weighted not re-ordered; the x-class framing is the parity factor (x1.6, measured
on both the MTP 60.4% and AR 62.2% faces) carried in flight by the vehicle-repair leg
as the shared G1 gate, with the mechanism class (draft pipeline / AR-path parity) as
the next x-class brick. The prefill cross-check: census clean, fix legs exposed,
controls named (§4.2).

**CONFAB INTERROGATION RESULT: SOUND, with 8 named gaps — no verdict-level confab.**
The exoneration claim is MEASURED (arm N + the in-window d89 control + the forensics:
the faulting kernel is the mmq family, not the rows_msg family, on the draft-head
stage4k prewarm path). The artifact-anchor attribution is two-legged — measured
in-leg (the verbatim A2/D2 signature, the same-hour box exclusion, the NEW [t4r]
tree-state differentiator 47-49k vs 0 lines) + inferred from precedent (the class
owner = the 265055a residual, per 10/10 verbatim faults across 5 distinct
2add222-based build states vs the clean-class {d89 artifact, W3.1.1-based rebuilds}
record) — and the A2/B3 precedent covers THIS fault class because it IS this fault
class, not an analogy; the card is not reusing the prior ruling without new controls.
The gaps, ranked: **G-6** (owed (1) as specified is the A2 recipe re-fire with a
10/10 fault prior; the clean-class W3.1.1-base rebuild is the higher-prior
d89-equivalent path — correct the owed spec in the next leg's contract, §3.3);
**G-2** (the -6.3% headline is the in-wheel A/B; the d89-relative isolated gain is
-5.2..-5.7%, and the "inside the +5-10% band" reference is a face conflation — the
e2e band is NOT verified by the isolated number; carry the DERIVED 43.0-44.3 t/s
planning class, §2.3); **G-1** (§7 mis-quotes the A2 terminal's owner-axis ruling —
the kqfg axis was resolved AGAINST ownership, owner = the 265055a residual; correct
the citation); **G-7** (the [t4r] trace axis is the named RCA handle the card misses —
first probe of the RCA leg); G-3/G-4 (the 15.6% and the 83.5/83.8 figures are not
exactly re-derivable as stated — correct or footnote); G-5 (the mechanical re-fire is
confirmation, not an independent control — count 10/10 fires, 2 independent in-leg
controls); G-8 (42.16 is 0.5pp outside the cited class floor — the control stands,
the label is a stretch). None of the eight changes the terminal's verdict, the K-gate
accounting, the fix number's class, or the owed items' targets.

**CHECK LINES:** zero-GPU read-only (bare mirror + contract fetches only; no box
engagement, no GPU, no build); persona 0; the review engages no fleet API (no
heartbeat/inbox in scope — EXIT after this report).
