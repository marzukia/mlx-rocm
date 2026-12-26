# COPE-CHECK-4475 — adversarial audit of RULING-4510 (G5b-4, the packed word-output decode win)

Read-only, this turn, at heads read by `git ls-remote` this run: record head
`4e9c0bce6ea33b4ea9d0d1cd03610d6f63b660ad` (hosted `candidate/r242-repeat-control`),
merged main `5708a0027ab31b2afe987d608d0153f8447451f5` (hosted; the `box` mirror's
`refs/heads/main` is `b5251cb7` — different head, see THE GAP item 6).
Bank audited: `evidence/p13-1218/r454-g5b/` (18 raw result JSONs read directly,
plus `analysis.json`, `PROVENANCE.json`, `G5B-0-MECHANISM.md`, `activity/`),
`r454-g5c/`, `r454-mtp-fixed-legs/`, `r454-g2-fix/`, `harness/pins/llama-anchors-9070xt-1209.json`,
`harness/pins/llama-mtp-anchors-9070xt-1214.json`, `evidence/p13-1218/BOARD-MANIFEST.json`,
`harness/f32_logits.py` (record tip and main blob), `mlx/backend/rocm/quantized/qmm.hip`.
Every figure below is recomputed by this reviewer from the raw absolutes, divisor named.

## VERDICT: BROKEN

The **measurement survives**. The **labels do not**. One load-bearing assertion is
contradicted by the record's own rule text and by a banked precedent (claim 5, C13),
and the single percentage the ruling puts in front of the operator to carry the
answer-key decision (82.02 for phi4-mini) is the one framing that no other measurement
in the record supports: on the record's own board baseline the same measurement reads
**79.79 – 80.56 per cent**, i.e. at the 80 line, not over it.

Per claim (operator's numbering):

1. paired gain — **WEAK** (the gain is real and enormous; three printed figures and the rate reconciliation do not re-derive as printed)
2. packed path doing the claimed job — **WEAK** (code and trace confirm the mechanism; the "wide read" identification and the "roughly half" ratio do not hold)
3. control-wheel concern — **WEAK** (right refusal, wrong face named, and part of the ordered card is already banked)
4. prompt columns UNGRADED — **WEAK** (right disposition, mechanism named is refuted by the raws; the bank already excludes the 8-bit regression)
5. score surface / C13 — **BROKEN** (the kernel keeps full width — but C13 as this record states it is FAILED, 9 rows out of 9)
6. MTP — **WEAK** (all three percentages re-derive; the "in every leg", the 2.4-3.5x bounds and the k=3 acceptance denominator are wrong)

## PER CLAIM

### 1. Is the paired gain real — WEAK (real; three printed figures untraceable)

Recomputed from the 18 raws, divisor 511 = the raw JSON's own `decode_tokens` field
(`generation_tokens` 512), per-process value = `steady/median_decode_ms` / 511:

| face | control per-process ms/token | mean | median | candidate mean | candidate median |
|---|---|---|---|---|---|
| phi4-mini | 13.495188 / 13.481590 / 13.476986 | 13.484588 | 13.481590 | 10.913694 | 10.914514 |
| mistral-7b | 11.320843 / 11.329237 / 11.335777 | 11.328619 | 11.329237 | 10.642366 | 10.642281 |
| gemma-4-e4b | 20.256223 / 20.266804 / 20.269593 | 20.264207 | 20.266804 | 16.949757 | 16.957582 |

- RULING-4510's table absolutes are the **medians of the three processes**, not the means
  (the means are what `analysis.json` prints as `mean_median_decode_ms`). It never names
  the statistic. On **mistral** the printed control `11.329197` matches *neither* the mean
  (11.328619) nor the median (11.329237) — the printed absolutes are not reproducible from
  one rule. Same face: printed gain `0.686975` is not the difference of its own row values
  (0.686917) and not the paired mean delta (0.686253). All gaps ≤ 0.15 per cent: immaterial
  to the verdict, material to "recomputed by me from the per-process absolutes".
- Gains and bars, recomputed: phi4 2.570895 (paired mean) / 2.567075 (printed); control
  between-process three-SE 0.016393 → **156.6x** ✓; mistral three-SE 0.012966 → **53.0x** ✓;
  gemma three-SE 0.012217 → **270.9x** ✓. Sign agreement **3/3 in all three faces** ✓
  (all 9 pairs negative). 18/18 rows `valid: true`, one wheel `ef04c7be…`, one harness
  `80cda916…`, one head `069c7383…` in every row (checked row by row, and `PROVENANCE.json`).
- Pin percentages re-derive: anchors 111.7 / 109.0 / 107.8 (`llama-anchors-9070xt-1209.json`,
  via `expected_*` fields in `analysis.json`). Median basis gives 66.41 → 82.02,
  80.98 → 86.21, 45.77 → 54.70 ✓; the doer's mean basis gives 66.391 → 82.030,
  80.984 → 86.206, 45.777 → 54.729.
- **The divisor defence guards a quantity that cannot move the claim.** Percentages and SE
  multiples are ratios of two quantities divided by the same divisor, so 156.6x / 53.0x /
  270.9x and 19.04 / 6.06 / 16.33 per cent are invariant to 511 vs 512; only the ms/token
  absolutes scale, by 0.2 per cent. "Under the matched 512 basis the gains are identical to
  two decimals" is therefore vacuous, not a check.
- **The rate reconciliation sentence is factually wrong.** `74.158761` and `91.628043` are
  the doer's `decode_tok_s_lane` column, and `lane` **is** the 511 basis
  (511 / (6890.624384/1000) = 74.1587, printed 74.158761; `decode_tokens: 511` in every raw).
  The doer's 512 column is the `matched` one: 74.303886 / 91.807355. So my divisor and the
  doer's printed rates need no basis reconciliation at all — both are 511 — the only real
  difference is statistic (mean-of-three-process rates vs median-of-three-process walls,
  ≤ 0.02 per cent). Correct one-sentence version: *both arms and both banked columns use the
  bank's own 511-step lane basis; my absolutes are medians of the three process walls, the
  doer's printed tok/s are means of the three process rates, and the 512 column in the bank
  is the `matched` one (74.303886 / 91.807355).*

### 2. Is the packed path doing the claimed job — WEAK (mechanism holds; two statements do not)

- Code read at the tip (working tree = `4e9c0bce`, file = the digested `80cda916…` harness):
  `harness/f32_logits.py:109-115` reads `MLX_ROCM_PACKED_WORD_OUTPUT` and gates `packed` on
  `w_src.dtype == mx.uint32 and hasattr(holder, "scales")`; `:117-120` skips the cache
  entirely when packed; `:137-147` calls `mx.quantized_matmul(hidden.astype(float32), w_src,
  scales=…, biases=…, transpose=True, group_size=…, bits=…, mode=…)`; `:152-153` the other
  arm does `mx.matmul(hidden.astype(float32), w32.T)` with `w32` from `_f32_weights`
  (`:57-71`, one `mx.dequantize` to float32, cached for the process lifetime). Main
  `5708a002` has no packed reader at all (179 lines, only a comment mentions packing; the
  call is the single `mx.matmul` at `:149` of that blob). So the one knob is the one branch,
  and the branch **is** "read the packed holder" vs "read the materialized full-width f32
  table". Nothing else differs: `env_knobs` are byte-identical across the 18 rows apart from
  the flag (diffed for the phi4 candidate trio: zero differences). The gain cannot come from
  an unaccounted arm difference. **This claim holds.**
- Engine side: the packed projection reaches the decode matvec family —
  `qmm.hip:4704-4705` prints `[qmm-path] QMV M N K`; `wide_ok` is at `:4841-4846`, the wide
  launch at `:4847-4875`, the kernel at `:3647-3712`.
- Activity proof: one process only (`R442-ENV-KNOBS` count 1 in `activity/log`), phi4-mini,
  wheel `ef04c7be…`, head `069c7383…`, `MLX_ROCM_PACKED_WORD_OUTPUT=1`. It carries 11
  `QMV M=1 N=200064 K=3072` lines (`activity/log:744 … :2650`) against 11
  `B-LPXDBG-CALL … hidden_shape=(1, 1, 3072)` decode calls — one vocab-width QMV entry per
  decode step. The other 352-per-shape lines are the 32 transformer layers × 11 steps, so the
  11/11 pairing is exact. Transfer to the timed arms is **sound in kind** (same wheel, same
  tree, same face, same knob; selection inputs M=1, N=200064, K=3072, bits=8, and the banner
  `warp=32`, so the branch conditions do not depend on the trace) **but the proof is not in
  the timed arms**: 0 of 18 timed logs contain a single `[qmm-path]` or `LPXDBG` line, and
  the activity record carries **no `harness_md5`** (the key is absent from
  `activity/phi4-mini-unprofiled.json`, while all 18 timed rows carry it). So the branch is
  proven in a sibling process, not observed in the timed ones.
- **The trace does not identify the wide kernel.** `:4705` fires *before* the wide / idot /
  tiled selection, so `QMV M=1 N=200064` proves "a QMV kernel on packed bytes", not "the
  wide one" (`wide_ok` additionally needs `has_bias`, Affine, group size in {32,64,128}). The
  ruling's §1 wording ("replacing the materialized full-width float32 word table with a
  packed read") is at the level the proof supports; any later strengthening to "the wide read
  is proven active" is not, and fleet memory already states it in that stronger form.
- **Arithmetic error in the mechanism sentence:** "recovers roughly half of the parity rig's
  measured 2.756121 ms/token" — recomputed 2.567075 / 2.756121 = **93.1 per cent**, not half.
  Against the bank's own byte-floor difference (`G5B-0-MECHANISM.md:7`: 4.414702658 −
  1.172655394 = 3.242047 ms/token) it recovers 79.2 per cent, i.e. the gain sits inside the
  physical bound — which is the sentence the mechanism paragraph wanted. The same line
  pre-registered a target of "approximately 2.08 ms/token"; the measurement printed 2.567,
  23 per cent **over** its own pre-registered expectation, and the ruling does not note the
  overshoot (it is inside the 3.242 byte bound, so it is not a void — it is unstated).

### 3. The control-wheel concern — WEAK (real, correctly blocks the board; risk mislocated; card partly banked)

- Deltas re-derive against `BOARD-MANIFEST.json` (rows: phi4 72.5113 tok/s = 64.916 pct =
  13.790954 ms/token, mistral 86.3763 = 79.2443 = 11.577250, gemma 50.2585 = 46.6220 =
  19.897132, all on wheel `7561f768`): **+1.475 / +1.739 / −0.845** points ✓ (the ruling's
  +1.49 / +1.74 / −0.85 are the median basis). In ms/token the phi4 gap is
  13.790954 − 13.484588 = **0.306366**, which is **18.7x** that arm's own three-SE (0.016393):
  the gap is not noise, and the signs differ per face, so no single constant fixes it.
- Is it big enough to invalidate a pass claim? **Yes, and it invalidates the phi4 claim,
  not the 7B claim.** Two reconstructions, denominators named (anchor rates 111.7 / 109.0 /
  107.8):
  - board absolute − paired mean delta: phi4 13.790954 − 2.570895 = 11.220059 → 89.126 tok/s
    = **79.79 pct**; mistral 11.577250 − 0.686253 = 10.890997 → 91.819 = **84.24 pct**;
    gemma 19.897132 − 3.314450 = 16.582682 → 60.304 = **55.94 pct**.
  - control-drift removed additively from the candidate percentage: phi4 82.030 − 1.475 =
    **80.56**; mistral 86.206 − 1.739 = **84.47**; gemma 54.729 + 0.845 = **55.57**.
  The 7B clears 80 under every reconstruction (84.2-84.5), so its pass does **not** hinge on
  the candidate's 0.687 — the control alone clears it, exactly as §2 says, and it still
  clears after the correction. The face whose 80-line verdict the wheel problem decides is
  **phi4-mini: 79.79 – 80.56 against the ruling's printed 82.02**, and §5 puts that 82.02 in
  front of the operator as the number that carries the answer-key decision.
- Is the ordered round the cheapest correct fix? **Not for phi4 — a zero-card wheel control
  is already in the record.** `r454-g5c/route-on` is a packed=0 arm on the **board wheel**
  `7561f768` (its `scripts/r454_g5c.sh:21` exports `MLX_ROCM_PACKED_WORD_OUTPUT=0` and
  `MLX_ROCM_F32_LOGITS=1`; `:35` leaves the wide route on) on the same face at the same
  511-step window, 5 steady reps: 7039.2676 ms / 511 = **13.7754747 ms/token** = 72.593 tok/s
  = **64.99 pct** — the board's 64.916 reproduced to 0.07 points **in a different session from
  the board's own run**. Two consequences the ruling did not draw: (a) the phi4 wheel+harness
  term is measured, 13.484588 vs 13.775475 = 0.290887 ms/token = 1.40 points; (b) since the
  board value reproduced in a fresh session, the "wheel/**session**" hedge narrows to the
  **build** — main → record tip is 1180 insertions over 7 engine files
  (`flash_attention_wmma.hip`, `hipblaslt_gemm.cpp`, `qmm.hip`, `eval.cpp`,
  `qmm_wmma_kernel.hip`, `device.h`, `r23_instrument.h`) — a face-signed decode change with a
  named cause, not machine state. Honest caveat: 5c ran a different runner
  (`scripts/r452_decode_probe.py`), so that pair carries a probe difference and bounds rather
  than settles; that is the one legitimate reason to still buy a same-runner control — for
  **two** faces, not three, and at 1 process per face rather than 3 (a 1.5-point effect
  against a 0.016-point three-SE does not need triplication). The card-free step the ruling
  skipped is simply printing the paired-gain reconstruction next to the absolute.

### 4. Prompt columns UNGRADED — WEAK (right call, refuted excuse, and the regression it kept alive is already excluded)

- "the bank labels none of them cold" is **false as read against the raws**: every rep in
  every JSON carries a `cold` field (`reps[0].cold = true`, e.g. phi4 packed1 pair0
  `prefill_wall_ms` 1363.2), and the digested medians come from `steady` (`n: 5`) which
  excludes it. Cold is labelled and excluded by construction.
- The 624 ms is not a cold artifact either. Per-rep steady prefill walls, phi4 packed1:
  pair0 205.7-209.9 (all 5 fast), pair1 622.4-625.7 (all 5 slow), pair2 622.4-625.6 (all 5
  slow); control arm 218.76 / 219.20 / 218.91 medians, tight. A 5-of-5 state inside the
  process, three identical processes apart from the flag, `env_knobs` diff zero.
- Does the bank separate "cold" from "a real 8-bit packed prefill cost"? **Yes — and the
  ruling said it cannot.** The candidate's pair0 prefill median 209.12 ms is **faster** than
  the control's 218.91 ms on the same 8-bit holder (`Phi-4-mini-instruct-q8full`,
  `activity/log:7`; `bits=8` in the trace lines), same session, same build, same input. A
  code cost cannot be absent in one process and 3x present in two others of the same binary
  and same input; so the systematic packed-prefill cost is bounded at ≤ the control value and
  the 624 ms is an unnamed **third** mechanism (a per-process memory/allocator or dequant-cache
  state) that the ruling never listed. Where to look, free: `MLX_ROCM_LAST_POS_LOGITS` is unset
  in these arms, so the prompt projection is (1, 978, 200064) — a 781 MB float32 logits tensor
  per rep — and the packed arm routes that M=977 shape into the engine's DEQUANT-EMM prefill
  branch (`activity/log:12-14`) with the dequant cache printing 6.27 GB inserts at process end.
- Does the anomaly contaminate the decode win? **No, and the ruling did not check this — I
  did.** Decode is uncorrelated with the prefill state: the two slow-prefill candidate
  processes are its *fastest* decoders (5577.317 / 5572.415 vs the fast-prefill process's
  5580.961 ms), and each process's 5 decode walls are tight (spread < 3 ms). The decode
  reading is safe whatever the prefill state is.
- Net: UNGRADED is the right disposition and the board's prompt rows should not move, but the
  stated reason ("unlabelled cold contamination vs a real 8-bit cost") is wrong on both halves,
  and order 3 ("re-measure with cold excluded and labelled") asks for what the runner already does.

### 5. Score surface and C13 — BROKEN (the kernel is clean; the rule sentence is not)

- Kernel accumulation, read: `qmm.hip:3670` `float acc = 0.0f`; per group
  `float s = load_scale_value<ScaleT, GROUP_SIZE, true>(scr[g])`, integer extraction
  `(wd >> (8*j)) & 0xFF` for BITS=8, `la += xv * q`, `lx += xv`, `acc += s*la + b*lx`;
  `:3709-3712` 32-lane `__shfl_down` tree, `out = static_cast<T>(acc)`. The instantiation the
  packed arm hits is `<float, float, GS, 8>` — `:4869-4871` selects `float, float` when
  `x.dtype() == float32`, which is what the harness passes (`hidden.astype(mx.float32)`,
  `f32_logits.py:138`). So **operand, scale math, accumulator and output are float32 end to
  end: no bf16, no fp16, no width loss in the decode word projection.** The answer to
  "does it silently compute at lower precision somewhere" is **no, not in the projection**.
  (The engine's *prefill* DEQUANT-EMM path does run bf16 — `activity/log:14` `DEQUANT inner:
  hipblaslt_avail=1 dtype=bf16 M=977` — but that is the model's own layers, live in both arms,
  not the packed projection; the answer-key digest is taken on the last decode row, shape
  (1, V) float32 in the raws.)
- Why the digest moves, stated correctly: the packed kernel **factors the group scale out of
  the sum** (`s*Σ(x·q) + b*Σx` with per-lane strided partials and a shuffle-tree reduce) while
  the control multiplies each dequantized weight — itself already rounded once to f32 by
  `mx.dequantize` — by x and sums in another order. Same width, different association and
  different reduction order. So a digest move is **expected by construction**, which is a
  better argument than "precision-neutral" — but it is not the argument the C13 rule accepts.
- C13 as the record states it: `GATE-CHANGELOG.md:396` "a checksum change voids the gain as
  C13 **regardless of wall time**" (same words at `evidence/p13-1218/r40-fix-design.md:11,20`
  and `evidence/p13-1218/wave-terminal.md:19`), and the precedent with these exact digits,
  `GATE-CHANGELOG.md:528` (R153): "Token streams and answer-key rows match but logits digests
  differ, so precision is **FAIL_C13** and the candidate is **EXACTNESS_BLOCKED**".
- What this bank holds: **the control arm matches the pinned logits digest in 9/9 rows; the
  candidate fails it in 9/9 rows, on all three faces** — phi4 `db90f032 → 84b883ee`,
  mistral `99f46d99 → 139ff183`, gemma `60d21dde → ccf51c2f` (`expected_logits_sha256` vs
  `output_logits_sha256`, row by row). Token streams match the pin in 18/18.
- So "keeps the precision rule of C13 intact (full-width results, packed storage)" restates
  C13 as an output-width rule to make it pass. By the rule as written and as applied to R153,
  this candidate is **FAIL_C13 / EXACTNESS_BLOCKED** and the gain is void until the operator
  waives or re-pins — which is exactly the decision §5 asks for. §1 and §5 disagree with each
  other, and the sentence that reaches the operator's eye first is the one that says "intact".
  Also: §5 names the digest move for phi4 only; it does not say the key is broken on all three
  faces, i.e. a three-face failure reported with one face's digits.

### 6. MTP — WEAK (readings re-derive; three statements mis-bounded or mis-based)

- Recomputed (`r454-mtp-fixed-legs/analysis.json`, `r454-g2-fix/analysis.json`, anchors
  `llama-mtp-anchors-9070xt-1214.json`): k=1 336/435 = **77.2414 pct** ✓ and
  57.526349/169.01 = **34.0372 pct** ✓; k=2 42.022840/175.81 = **23.9024 pct** ✓; k=3
  465/696 = **66.8103 pct** ✓ and 41.371167/183.16 = **22.5874 pct** ✓. All three of the
  ruling's readings are right, including "42.022840 = 23.90 per cent" (it is a tok/s rate, not
  a percentage — fleet memory entry 2052 carries the unit slip, the ruling does not).
- "2.4-3.5 times under the 80 per cent line": true range **2.350x / 3.347x / 3.542x**
  (80 ÷ 34.0372, ÷ 23.9024, ÷ 22.5874). The printed bounds round both ends inward; state
  2.35-3.54x. Conclusion unchanged.
- "257 against a requested 256 … in every leg": **the direction is right, the scope is wrong.**
  `scripts/r454_mtp_probe_fixed.py:129-130` computes `lane = 255/decode_wall_s` and
  `matched = 256/decode_wall_s` while the loop emits 257 (`emitted_count: 257`) — so a 257-token
  wall divided by 255 or 256 under-reads by **0.78 pct or 0.39 pct**, and that is the whole
  size of the bias. But the **k=2 leg emitted exactly 256** per rep
  (`r454-g2-fix/analysis.json` attempt2 `per_rep`), so that leg's matched-256 rate carries no
  overshoot bias at all: "in every leg" is refuted by the banked k=2 leg the same paragraph
  uses. Also the three legs come from two banks and two probe runs (k=1 and k=3 from
  `r454-mtp-fixed-legs`, k=2 from `r454-g2-fix`), same wheel `7561f768` and same head
  `5708a002` in all three (checked) — so "all three gated legs … on the corrected probe" is
  true of the build, not of the instrument.
- The acceptance column mixes bases — the failure the operator made me own one ruling earlier
  (RULING-4509 A3, mixed bases in one table). The frozen pin's acceptance is
  **accepted/draft-generated** (`115/140 = 0.82143`, `147/215 = 0.68372`, `161/280 = 0.575`).
  Our `draft_proposed` is the generated count (k=1 435, k=3 918; k=2 684). So like-for-like is
  **77.24 pct (k=1, equal to published since proposed = evaluated), 62.28 pct (k=2, the figure
  fleet memory 2052 already banked as 426/684), and 465/918 = 50.65 pct (k=3)** — below the
  reference at every leg. Published 66.81 pct for k=3 is `accepted/evaluated`, a denominator
  the pin never uses, and sitting next to the pin's 0.575 it reads as **above** the reference
  when on the pin's basis we are 6.9 points **below** it.

## COPES FOUND

- **The label that clears a failure** (class 5) — RULING-4510 §1 "keeps the precision rule of
  C13 intact"; the record's C13 text (`GATE-CHANGELOG.md:396`) and precedent (`:528`, R153)
  say the same digits are FAIL_C13 / EXACTNESS_BLOCKED.
- **The self-graded pass** (class 9) — §5 "lifts the row from 66.41 to 82.02" chosen as the
  headline while §2 of the same ruling rules that baseline unusable; the reconstruction §2
  demands (79.79-80.56) is printed nowhere.
- **The wrong denominator** (class 3) — MTP k=3 acceptance on `accepted/evaluated` beside a
  pin that records `accepted/generated` (66.81 vs 50.65 like-for-like); also "roughly half of
  2.756121" for a 93.1 per cent ratio.
- **The stale/derived-as-measured number** (class 2) — "the doer's printed rates … on a
  different token basis" for a column that is on the *same* 511 basis; the mistral absolutes
  reproducible from no single statistic; "in every leg" for an overshoot absent in one leg.
- **The footnote that does the void's job** (class 1) — the 9/9 candidate digest failures
  reported as one face's digits; the 624 ms prefill state parked as "UNGRADED context" with a
  cold excuse the raws refute.
- **The mechanism story told as a measurement** (class 4) — "the packed **wide** read" proven
  only to the QMV family (`:4705` prints before kernel selection), and with **zero** path
  trace in the 18 timed logs plus no `harness_md5` in the activity record.
- **Re-bought evidence** (class 11's cousin) — the ordered wheel control for phi4 duplicates
  an arm that already exists at `r454-g5c/route-on` (board wheel, packed=0, same window).
- Not found: no invented gate (the 80 line and the MTP legs carry operator msgIds and the
  manifest `gate_note` quotes the N/10 correction), no hardware excuse (the ruling blames its
  own order, and I found no machine-state claim that survives — the prefill anomaly is a
  per-process software state, and I explicitly did not call it "the machine").

## REFUTED BY EXAMPLE

- **R153, `GATE-CHANGELOG.md:528`** — the same shape of result (token streams and answer-key
  rows match, logits digests differ) was ruled **FAIL_C13 / EXACTNESS_BLOCKED**, not "C13
  intact". The precedent is in this repo, on the branch I am ruling from.
- **`r454-g5c/route-on`** — the record already contains a packed=0 arm on the board wheel at
  the board window reproducing the board's phi4 row to 0.07 points in a new session. That
  refutes both "the wheel/session pair is unresolvable without card" and "the gap might be
  session state": the board value came back in a different session on the board build.
- **The bank's own phi4 packed1 pair0** — prefill 209.12 ms against the control's 218.91 ms
  on the same 8-bit holder: refutes "a genuine packed-path prefill cost" without new card.

## THE GAP (asserted with no evidence in the record)

1. "the gain recovers roughly half of the rig's 2.756121" — no derivation printed (it is 93.1 pct).
2. Which QMV kernel ran in the timed arms — no observation exists (no trace in the 18 timed
   logs); the ruling's word "packed read" is the honest ceiling of what is banked.
3. The cause of the 624 ms steady-prefill state — unexplained in the bank; no memory/allocator
   counters in the 5b result JSONs (the activity JSON has `active_before_bytes`-style fields
   only in 5c), so the third mechanism is unnamed and unpriced.
4. That the board's graded rows were measured with the same runner as 5b — the ruling never
   compares runners; 5b used the r70 runner, 5c used `r452_decode_probe.py`, and the board rows
   come from `r446-decode-battery`. Three probes, one comparison.
5. Whether `holder.biases` is non-null on all three faces (a `wide_ok` condition at
   `:4843`): the byte-floor line in `G5B-0-MECHANISM.md:5-7` implies it, nothing records it.
6. Hosted main `5708a002` versus the `box` mirror's main `b5251cb7` differ; fleet memory 2054
   already flags a mirror lag on the record branch. Nothing in this bank depends on it, but the
   "hosted and mirror heads verified identical" provenance line should not be re-used without
   a fresh read.

## CHEAPEST NEXT TEST

One card-free step settles the biggest open item (whether phi4-mini clears 80):

> Read `r454-g5c/route-on/phi4-mini-unprofiled.json` `steady/median_decode_ms`
> (7039.2676 ms) beside `r454-g5b` phi4 packed0 (6890.6244 ms mean, 511 basis), and publish
> **board absolute − paired mean delta** next to the absolute: 11.220059 ms/token =
> 89.126 tok/s = **79.79 pct of the 111.7 pin**, with the drift-removed percentage reading
> **80.56**.

Expected reading of each outcome: if the operator accepts the paired-delta estimator, phi4
lands **at** the line (79.79-80.56) and the 7B lands clear (84.2-84.5) — so the pass sentence
must be rewritten before it reaches him, and only the 7B can be called over the line from this
bank. If he requires a board-build absolute, then the wheel control to buy is **two faces
(mistral, gemma), one process each, on `7561f768` with the same runner as 5b** (~2 minutes, not
4), because phi4's board-wheel arm is already banked. Independently and free: re-label this
candidate **mechanism PASS + FAIL_C13 + EXACTNESS_BLOCKED** (R153's words), print the
three-face digest table, and keep §5's operator question exactly where it is — the answer-key
decision is the waiver, not a C13 pass.

## WHAT HOLDS (so the win is not thrown out with the labels)

18/18 rows valid on one wheel/harness/head; 75/75 `MD5SUMS` verify at the audited head and the
build log, build session env and symbol scan are tracked (`git ls-files` counts the three);
token streams match the pinned answer key in 18/18 including all 9 candidate rows; the control
arm is digest-neutral 9/9; the paired decode gain re-derives at 2.567 / 0.687 / 3.309 ms/token
against between-process three-SE of 0.0164 / 0.0130 / 0.0122 ms/token with 3/3 signs, inside
the bank's own 3.242 ms/token byte floor, on three families, with the only arm difference being
one env knob gated in `harness/f32_logits.py:109-153`. The win is real. The pass sentence, the
C13 sentence, the prefill excuse and the MTP acceptance column are not.
