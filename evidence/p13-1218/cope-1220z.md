# COPE 4153 — R47–R49 (2026-12-19 23:19Z → 2026-12-20 00:15Z), mlx-rocm gdn-fused, cloudy's judgement

## VERDICT: BROKEN

Three headline conclusions do not survive recomputation from the bank:

1. "ROUTE-ONLY SPEED at 419 is 3.4725x" — the same bank factors it into route 1.9243x × state 1.8046x (product matches to 0.002%). It is route+state, not route-only.
2. The phi4 accuracy contrast label "17x" has no derivation anywhere in the bank and matches no ratio I can recompute (closest: 9.74x scale-normalized, 70.97x absolute).
3. The R49 lead defect ("the BF16 dequant/T-rounded store is why phi4 errs") is refuted as a discriminator: the T-rounded store is on every face, phi4's *exact* route carries the same 71x gap, and the two faces differ in bit width (8 vs 4), engine dtype (bf16 vs f16) and checkpoint provenance (lane-converted vs upstream).

The qualitative direction of R49 (phi4-specific, not an engine-route property) survives; the numbers and the causal lead do not.

Cloudy’s accepted R53 ruling adds a binding scope to every error-versus-f64 number in this wave: each has a BF16-weight reference. MLX float64 dequantize returns values already rounded to the scale dtype, so the witness is not true arithmetic and the accuracy ladder compares arithmetic paths, not distance from exact math. This scope applies wherever the 0.0566/0.0655 ladder or the 9.7–12.7x normalized contrast is cited.

---

## PER ASSERTION

### A1 — "the graded face measured pipe" — PARTLY FOLLOWS, scope over-reach

Source read: `evidence/p13-1218/r47-cope/graded/{analysis.json,rc,report.md,run.log,run-manifest-phi4-mini.json}`, `evidence/p13-1218/r47-cope/provenance.json`.

Follows:
- The graded harness (`harness/run.py`, `GATES: PASS` at run.log:345213, rc=0, gate2 prefill over `identity_run`) did print the route: run.log:66302-66309 `[qmm-path] PREFILL-SELECT M=977 ... -> DEQUANT`, `DEQUANT-EMM M=977`, `DEQUANT inner: hipblaslt_avail=1 dtype=bf16 M=977`; dcache atexit `hits=1250 inserts=125` (run.log:345214). Instrument class = the graded one. Confirmed.

Does not follow as stated:
- Wheel: leg B ran `libmlx 948ec28b6eb0874422b52f65b7909d60` / commit `31b6741f` (provenance.json `graded_B`). The published board face is the accepted post-boundary wheel `7f741814096164ab1883328c11882965` (`briefs/r23.md:5`, `briefs/llama31-confirm.md:3`, `lpxb3/terminal.md` every PASS row). Two different binaries. "The graded face is pipe" is **measured on 948ec28b, inferred on 7f741814** (the 7f741814 banks show 125 warm hits/pass — memory [839] — counters, not route prints).
- Wall: this run's own prefill med = 0.1747 s (analysis.json `prefill_walls` [0.1617, 0.1747, 0.1755]) → 978/0.1747 = **5597.6 tok/s = 58.25%** of the 9609.1 pin. The "65.6%" face is the 155.2205 ms set (978/0.1552205 = 6300.5 tok/s = 65.57%). Delta **+19.48 ms = +12.55%**, which is **3.57× the accepted 5.454 ms scatter band**. The route print and the 65.6% face are not the same state, and the changelog row joins them ("the graded production face is BF16 pipe").
- "WMMA=0": true only for the M=977 prefill group. The same log carries **1003 `[qmm-path] WMMA` lines at M=30** (run.log:344659-344697) — the decode leg runs WMMA. The JSON read string `GRADED_PRODUCTION_FACE_IS_BF16_PIPE_NOT_WMMA` is prefill-scope only; the decode leg (the operator's parity leg) is the opposite route.

### A2 — "route-only speed 3.4725x / the shortcut is 3.5x faster" — REFUTED AS DENOMINATED

Source read: `r47-cope/onewheel-analysis.json` (arms + `comparison`), `r47-cope/r47-prefill-analysis.json` (arms + `ratios`, its own label `SAME_FORM_CROSS_BUILD_RATIOS_NOT_ROUTE_ONLY`), GATE-CHANGELOG.md:380.

Recomputed by me from the banked medians (all four arms, wheel `c23b6b48`, all prefill-only, token_count=0):
- exact419 251.7409085 (hits=0, inserts=0, effective_cap=0, paths QMV 128 + WMMA 125)
- cold_pipe419 130.825204 (hits=0, inserts=0, effective_cap=0, paths gemm:pipe 125 + DEQUANT 125)
- warm_pipe419 72.4955615 (hits=125, effective_cap 6272581632, same pipe paths)
- exact/warm = **3.472501**; exact/cold_pipe (same state, same wheel) = **1.924254**; cold/warm = **1.804596**.
- 1.924254 × 1.804596 = 3.47242 vs the banked 3.472501 → **0.002% agreement: the whole 3.47 headline is route (1.92) times cache-warm state (1.80)**.

The A-pair ratios are worse denominated: 251.1882175/71.6172695 = 3.507369 across wheels `f295518b` vs `948ec28b`; 522.208395/140.3381885 = 3.721071 across `b1193918` vs `948ec28b` — three binaries, exact arm cache-off, pipe arm cache-warm, in every pair.

Consequence: the sentence "the shortcut is 3.5x faster at ordinary lengths" overstates the route effect by 1.8046×, and the R48 ruling deprecates a 2.00x figure ("the earlier 2.00x was a cross-build composite") in favour of 3.4725x labelled "ROUTE-ONLY" — while the like-for-like ratio in the same bank is 1.9243x, i.e. closer to the number that was dropped.

### A3 — accuracy ladder absolutes: correct; the cross-model verdict and the "17x": wrong denominator

Source read: `r48-c18/analysis.json` (`arms`, `pairs`, `phi4_context`, `attempt2.witness`), `r48-c18/attempt2/*/accuracy.json`, `r48-c18/terminal.md`, `r47-cope/r47-prefill-analysis.json` (`f64`), `r48-c18/r43_f64_probe.py`, and the banked logits `.npy` headers/payloads (struct-parsed, no numpy).

Follows:
- Every absolute I checked matches the bank: phi4 419 exact 0.05660729498283299 / pipe 0.06546096856297538; 977 exact 0.1407482516579201 / pipe 0.10216368153559285 (r47-prefill `f64`); llama31 419 pipe 0.0007977076179782306 / exact 0.0007976867850260476; llama31 977 pipe 0.0007862836705050754 / exact 0.0007862962699116377; mistral 419 pipe 0.0005996047775160412 / exact 0.0005996006479524474.
- Same witness procedure on all three faces: `mx.dequantize` + chunked `mx.matmul`, dtype float64, `Device(cpu, 0)`, chunk_size 8192, arm-specific hidden/reference arrays and MD5s (`r48-c18/analysis.json:attempt2.witness`, per-arm `witness_provenance`). The phi4 419/977 numbers come from the same probe family (`r43_f64_probe.py`) run by the R47 legs. Method parity: yes.

Does not follow:
- The **absolute** cross-face ratios are not 17x, they are: 0.0566073/0.000797687 = **70.97×** (phi4-exact419 / llama31-exact419); 0.0654610/0.000797708 = **82.06×**; 0.1407483/0.000786296 = **179.0×**; 0.1021637/0.000786284 = **129.9×**; against mistral 0.0005996: **94.4× / 109.2× / 234.7× / 170.4×**. The "17x" label (GATE-CHANGELOG.md:381, `r48-c18/analysis.json:278`, `scale-path-read.md:5`) has no derivation and no pair matching it.
- Cross-model absolute error is not comparable: I computed mean |logit| from the banked logits arrays — phi4 **15.328** (exact419), 15.315 (pipe419), 15.969 (pipe977); llama31 **2.104** (419), 1.557 (977); mistral **3.712**. Scale ratio phi4/llama31 = 15.328/2.104 = **7.29×**. Normalized (mean_abs ÷ that arm's own mean |logit|): phi4 **0.3693% / 0.4274% / 0.6398%**; llama31 **0.0379% / 0.0505%**; mistral **0.0162%**. Normalized phi4/llama31 = **9.74× / 11.28×** (419) and **12.67×** (977 pipe). So the true contrast sits between the label (17×) and the absolute (71–179×) — the bank quotes neither normalized ratio, and the label it does quote is unsupported.
- The verdict PHI4_SPECIFIC_NOT_ENGINE_PROPERTY still holds on this evidence (route delta on llama31/mistral is 2.1e-8 / 1.3e-8 / 4.1e-9, `fraction_abs_gt_1e-2 = 0.0`), but it is **not** a claim about the *pipe route's* accuracy: phi4's exact route is already 71× (absolute) / 9.7× (normalized) off llama31. "Re-scoped per face" is right; "the fast route costs faithfulness on phi4" is only the 15.6%-of-a-71×-gap slice.

### A4 — the phi4 scale-cast lead — REFUTED AS THE DISCRIMINATOR

Source read: `r48-c18/model-scale-metadata.json`, `r48-c18/scale-path-read.md`, `mlx/backend/rocm/quantized/qmm.hip:4045-4055, 4205-4216`, `mlx/backend/rocm/quantized/dequant_packed_kernel.hip:1-35`, graded run.log route prints, `r47-cope/r47_prefill_run.sh:33`, `r47-cope/r47_onewheel_run.sh:35`, `r48-c18/c18_run.sh:83-88`.

What the code says (verified): `qmm.hip:4212 array w_dequant(w_dequant_shape, x.dtype(), ...)` — T is the **activation** dtype, not the scales dtype. `dequant_packed_kernel.hip:21-22` upcasts scale/bias to float for the arithmetic; the store is back to T. `qmm.hip:4050` requires `scales.dtype() == x.dtype()` for the fused WMMA route. So scales-dtype BF16-vs-F16 is a **proxy for the face's compute dtype** (bf16 vs f16), and the T-rounded store exists on all three faces.

What actually differs, and the arithmetic:
- **Bit width.** The graded phi4 face prints `bits=8` with `K=3072` on 2378 route lines (`grep -o bits=` on `graded/run.log`); the metadata is consistent: scales [200064, 48] ⇒ 3072/64 groups, U32 [200064, 768] ⇒ 768×(8/1 byte-pack at 8 bits) = 3072. llama31: scales [128256, 64] ⇒ 4096/64, U32 [128256, 512] ⇒ 512×8 = 4096 at **4 bits**; mistral likewise. So phi4 = 8-bit weights, llama31/mistral = 4-bit. **Group size is 64 on every face** — that alternative dies.
- bf16 carries 8 significand bits. An 8-bit-quantized weight takes 8 significand bits for its level index before the scale is applied; storing the dequantized value in bf16 clips the low end of that resolution. Measured phi4 normalized error 0.369%/0.427% vs bf16 step 2⁻⁸ = **0.391%**. llama31 normalized 0.0379% vs f16 step 2⁻¹¹ = **0.0488%**. Dtype-predicted ratio 8.0×, measured normalized ratio 9.74× — the bit-width/dtype story accounts for the cross-face gap; the "scale dtype cast" story (a ~2-bit scale-storage difference, 4× at most, and already upcast to float in the kernel) does not.
- Both phi4 routes round to T (pipe: `w_dequant` in T; WMMA: `sB` stays T). So an f16 `w_dequant` cannot remove the phi4 **exact**-route 0.0566 — and the prediction "an F16 dequant path should reduce phi4 pipe mean_abs at 419 ... toward the cross-face 0.0006–0.0008 class" implicitly requires the activations and the whole face off bf16 too, which is a different (bigger, face-level) change than the lead as written. As a prediction it over-promises ~70× on the absolute scale (~8× on the normalized scale).
- **Provenance.** phi4 runs from `<HOME>/models/Phi-4-mini-instruct-q8full` (lane-converted), llama31/mistral from `mlx-community/...-4bit` hub snapshots (`r47-cope/r47_prefill_run.sh:33`, `r47-cope/r47_onewheel_run.sh:35`, `r48-c18/c18_run.sh:83-88`). The BF16-scale/bits=8 face may be an artifact of that conversion. The bank never records this: `analysis.json:phi4_context` carries no model source, and the R49 read reasons about "phi4" as if it were the same class of checkpoint as the other two.

Verdict: the lead is a **mechanism story**, and the discriminating variable named in it (the T-rounded bf16 store) is common to all faces and both routes. The discriminator is bit width + engine dtype + checkpoint provenance — none of which the R49 read tested or named.

### A5 — the llama.cpp internals claim — UNSUPPORTED (external knowledge, unbanked)

Searched: `grep -rn "32-bit register|full 32-bit|never store a rounded|rounded copy|registers" evidence/ GATE-CHANGELOG.md` → 0 relevant hits (one unrelated filename match). What IS banked about llama.cpp:
- Model-level rates only: `harness/pins/llama-anchors-9070xt-1209.json` (phi4 row prompt_n 978, prefill_ms 101.778 = 9609.1 tok/s; gguf `Phi-4-mini-instruct.Q8_0` md5 638ab78d, prompt_sha d28eebde), `r35aa6/` (arm_420/500/978 logs + rc, model-level).
- The reference-side kernel partition is blocked: `r47-cope/wmma-efficiency.md:8` "Rocprofv2 is unsupported on this NAVI4x class"; GATE-CHANGELOG.md:19 (P4 row) "their build carries no per-op split ... the bucket-vs-bucket comparison cannot be made".
- The bank also carries a live disagreement about the reference's own rate: P4 re-measured 119.31 ms / 8197.34 tok/s (17% below the frozen pin) and was labelled "do not quote 8197 as a denominator".
So "they dequantize into full 32-bit registers and never store a rounded copy" is not banked here — it is external knowledge presented as fact. Note it also pre-empts the operator's veto in the wrong direction: the pipe route already stores a full dequantized copy (dcache peak 6,272,581,632 bytes = 6.27 GB, graded run.log:345214), and bf16→f16 costs **zero** extra bytes, so the operator's "we're not dequanting to 32-bit, imagine the amount of ram" line does not apply to the R49 lead at all.

### A6 — the op-line sentences — NOT PURE SPEED; two unsurfaced items

The sentences are not in the bank (grep for "pure speed|accuracy-neutral|13% faithfulness|3.5x" over evidence/ + GATE-CHANGELOG.md → only an unrelated P12 "3.5x the GEMM per-token count"). Judged against the bank they were made from:
- "accuracy-neutral on healthy models" — measured on 2 faces (llama31, mistral), route deltas 4.1e-9…2.1e-8. "Healthy" is a label that clears: no face is designated healthy by any criterion in the bank, and phi4 — the only face at the parity bar problem — is route-dependent. Scope ("which faces") is not in the sentence.
- "~13% faithfulness at ordinary lengths on phi4": the banked number is **+15.6405%** (pipe vs exact at 419, pipe base 0.05660729498283299 → 0.06546096856297538: ratio 1.156405). The 13% is the same pair on the other base (1 − 0.0566073/0.0654610 = 13.59%). Both describe one ratio; the op line used one base without naming it, and neither is a "faithfulness" figure — no answer-key or token-level instrument is attached (r44-c18/register-correction.md:6 already rules the 15.64% a logits-vs-f64 comparison that "does not rank the true-quantized path").
- "extend the fast route to every prompt length" rides on the 3.4725x route claim, which is 1.8046x state (A2). Like-state it is 1.9243x. Also at 977 the pipe route is the **more accurate** arm (0.1022 vs 0.1407, r47-prefill `f64`), so the extension is not uniformly an accuracy loss — the R49 story ("the cost is at ordinary lengths") needs both lengths stated, and the recommendation was made with only the 419 side quoted at the op line.
- Not surfaced: the mistral reading discrepancy. The bank voids that arm outright — `lpxb3/terminal.md:8` `FACE mistral-7b status=DIFFERENT_STATE evictions=[219,219,219,219,219,139] rc=2`, no median_ms published, and `lpxb3/terminal.md:9` `BOARD PASS_FACES=4/6`. Any 84.5-vs-78.2 tension was a 4/6-board-with-a-void-mistral-arm problem, i.e. the 84.5 side had no banked home. That is a footnote-void item that was noticed and not put on the line.

---

## COPES FOUND

| # | Class | Where | What |
|---|---|---|---|
| 1 | wrong denominator | GATE-CHANGELOG.md:380 ("ROUTE-ONLY SPEED at 419 is 3.4725x"); op-line "3.5x faster at ordinary lengths" | The ratio is exact-cold / pipe-**warm**. Leg D in the same bank (130.8252/72.4956 = 1.8046) is the state part; route-only same-wheel same-state is 1.9243. |
| 2 | stale number / regression-as-follow-up | GATE-CHANGELOG.md:380 ("the earlier 2.00x was a cross-build composite") | A 2.00x figure was deprecated for a 3.4725x one; the corrected like-for-like ratio (1.9243x) is the number that was dropped. |
| 3 | unsourced status | `r48-c18/analysis.json:278`, `scale-path-read.md:5`, `terminal.md:10`, wave-terminal.md R49 row, GATE-CHANGELOG.md:381 — "Cloudy's contrast label is 17x (retained)" | No derivation, no denominator, no pair recomputes to 17. |
| 4 | cross-model denominators | same rows | Absolute mean_abs compared across faces whose logits differ 7.29× in scale; the normalized column (9.7–12.7×) exists nowhere in the bank. |
| 5 | mechanism story as measurement | `r48-c18/scale-path-read.md` "Discriminating prediction ... BF16 ... is the lead defect ... PREDICTION_NO_CARD_NOT_MEASURED" | The named discriminator (T-rounded store, scales-dtype proxy) is present on all faces and both phi4 routes; the variables that do differ (bits 8 vs 4, bf16 vs f16 engine, lane-converted checkpoint) are untested and unnamed. |
| 6 | label-that-clears | op-line "healthy models" | No face is designated healthy by a banked criterion; the two faces measured are 4-bit f16 upstream checkpoints, phi4 is 8-bit bf16 lane-converted. |
| 7 | footnote-void | `lpxb3/terminal.md:8-9` | mistral arm DIFFERENT_STATE rc=2 (evictions 219) with the board at 4/6; the noticed 84.5-vs-78.2 discrepancy was not put on the line. |
| 8 | cross-state pairing (new class) | `r47-cope/r47-prefill-analysis.json` pairs used in the ruling | Every A-pair (3.5074, 3.7211) pairs an exact arm with `effective_cap=0`, hits=0 against a pipe arm with hits=125 — across three different wheels (f295518b, b1193918, 948ec28b). |
| 9 | self-graded pass (scope drift) | `r47-cope/graded/analysis.json` `read: PREDICTION_CLOSES_GRADED_PRODUCTION_FACE_IS_BF16_PIPE_NOT_WMMA` | The counters close the M=977 prefill claim only; the same log has 1003 WMMA lines at M=30 (decode leg). The blanket "face is pipe, not WMMA" is broader than the measurement. |
| 10 | wheel-transfer | `r47-cope/provenance.json` + GATE-CHANGELOG.md:378/380 | Leg B wheel 948ec28b ≠ board wheel 7f741814; leg B wall 174.7 ms ≠ accepted 155.2205 ms (+19.48 ms, 3.57× the 5.454 ms band). The board-face conclusion rides across both. |

## REFUTED BY EXAMPLE

- 1.924254 × 1.804596 = 3.47242 vs banked 3.472501 (0.002%). "Route-only" cannot be 3.4725 when the same wheel's cache-off pipe arm is 130.8252 ms.
- phi4-exact419 (0.0566073) is 70.97× llama31-exact419 (0.0007977) although both take the same WMMA route family and the same T-rounded store. A route-only cause cannot produce a 71× gap on the route it does not use.
- Normalized error lands within 1.16× (phi4, bf16 2⁻⁸ = 0.391%) and 1.29× (llama31, f16 2⁻¹¹ = 0.0488%) of the raw dtype step sizes, and the dtype-predicted ratio (8.0×) lands within 1.22× of the measured normalized ratio (9.74×). The scale-storage story predicts at most 4× and is upcast to float in the kernel before use (`dequant_packed_kernel.hip:21-22`).
- The phi4 metadata is arithmetically consistent with **8-bit** weights (scales 48 groups ⇒ 3072 at group_size 64; U32 768 × 4 bytes-per-… at pack 4 ⇒ 3072) and the engine's own print says `bits=8`. Group size 48-vs-64 is refuted: 3072/48 = 64 and 4096/64 = 64 — same group size on both faces.

## THE GAP

Nobody in this lane has ever measured the phi4 face against a reference that shares its bit width and compute dtype, and nobody has named which property of that face sets the ~10× normalized (71× absolute) error: **bit width (8 vs 4), engine dtype (bf16 vs f16), or the fact that the phi4 checkpoint is a lane conversion (`models/Phi-4-mini-instruct-q8full`) while the other two are upstream mlx-community 4-bit repos.** The accuracy ladder, the "phi4-specific" verdict and the f16-dequant lead are all built on a three-face comparison whose faces differ in three variables at once. The llama.cpp standard points exactly there: the operator's exemplar runs *its own* 8-bit phi4 (Q8_0, md5 638ab78d) at 9609.1 tok/s with the graded answers, so an 8-bit phi4 face at ~0.4% logits error on this card is not forced by the card — it is a property of how our face is built and cast.

## CHEAPEST NEXT TEST

**Read (zero card, zero build, one file):** dump the quant config of the phi4 arm's checkpoint — `cat $HOME/models/Phi-4-mini-instruct-q8full/config.json` (the `quant` block: `bits`, `group_size`, `class_names`) plus `model.safetensors` header dtype of any F16/F32 tensor, into a carded read note.
- If `bits == 8` and/or the config names a lane-side conversion → the R49 lead is demoted: the variable to change is the **face** (bit width / compute dtype), and the "bf16 scale cast" experiment is predicted to move the phi4 number by ≲8× normalized, not ~70× — the option-1 f16-dequant build should not be paid for until that is priced.
- If `bits == 4` (contradicting `bits=8` in the route print) → the metadata read is wrong somewhere and the whole A4 chain (including my 8-bit representability arithmetic) goes back to the raw arrays.

**The one carded arm that settles the biggest item, and it is cheaper than what it gates:** CPU-only (no card, no build, minutes) — re-run the *existing* witness probe (`r48-c18/r43_f64_probe.py` shape) for the phi4 419 pair with the reference dequantized weights rounded to **bf16** before the f64 matmul, i.e. an f64-vs-bf16-representable reference instead of an f64-vs-exact-storage reference.
- If the phi4 pipe/exact mean_abs collapses from 0.0655/0.0566 to the ~0.00x class, the gap is pure dtype/representability and the f16-dequant build is the right job (it must also cover activations).
- If it stays ~0.05–0.07, the dtype story is dead too and the phi4 defect is somewhere else in the phi3 path — in which case the option-1 build was the wrong next experiment and no card time should go to it.
Either outcome is decided without a wheel rebuild and without card time, and it gates an R49 option-1 build (a kernel change + rebuild + two graded arms + a board).

## Scope of this audit

Read-only. No builds, no runs, no model loads, no nm/objdump. Files opened (capped reads + greps): the R47/R48 evidence above, three kernel files at named line ranges, `harness/pins/llama-anchors-9070xt-1209.json`, `GATE-CHANGELOG.md` rows 376–381, `lpxb3/terminal.md`, five banked `logits_*.npy` parsed with `python3 struct`. Excluded per order: the frozen anchor values, the decode-a2 battery provenance, R41–R46 medians, card-time ledger arithmetic.
