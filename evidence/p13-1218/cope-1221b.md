# COPE 1221b — R138/R142/R144/R145 judgements and the closure arithmetic (cloudy's ruling), mlx-rocm

Reviewed read-only at `15c5ee0` (the actual `candidate/r116-retile` tip: "R143: add reference
partition drivers", which sits ON TOP of `5212696` R144). No build, no GPU run, no new numbers:
every figure below is recomputed from a banked file that I opened this run.

## VERDICT: BROKEN

The ruling's newest negative is not a negative. A1's label ("R144 falsified the per-lane
scale-ownership site") is contradicted by the source it was tested in: at `89b39a4` the broadcast
cannot change any value the rescale site reads, so the identical digests were the EXPECTED result
and falsify nothing (R144 is the fourth value-level no-op in this family, the exact failure mode
the predecessor audit broke on R129/R131/R135). A4's direction is refuted by a banked line: the
re-tile arm measured `blocks_per_CU=5` at R124/R135/R138, and the window growth took it to 3 — the
gain in the sentence exists only against the shipped path (2). A6's total is 5 s high against the
stamps (802 s, not 807 s) and misses 47 s of stamped dead attempts. A7's percentages are exact but
its "24-28 ms short" takes the 24 from a base that is not an endpoint of the range it prices.
The A3 conclusion (the overrun ended the gross error) survives — on an argument stronger than the
one published — but "proven" and "two independent repairs" do not, and the placement half of the
mechanism is still not in any file.

---

## PER ASSERTION

### A1 — "R144 falsified the per-lane scale-ownership site" — LABEL REFUTED, data re-derives

Sources read: `evidence/p13-1218/r144-window/session-summary.json`, `compare-r142.json`,
`terminal.md`, `code-read.md`, `occupancy.txt`, `sweep/{flag0.log,flag1.log,session.log,invariant/d128.json}`,
`git show 89b39a4 -- mlx/backend/rocm/flash_attention_wmma.hip`, and the same file at `89b39a4`
lines 318-382 and 405-430 (current tip `15c5ee0` is identical: `scale_reg` at 208/210/382/422).

- The three flags re-derive exactly: `flag_off_invariant_pass=true`, `launched_bitwise_fail_count=8`,
  `strict_sweep_pass=false`, `r142_flag1_digest_match_count=11`; `compare-r142.json` carries
  `same_as_r142: true` on 11/11 cases (d128 flag1 `469e1fa5…` in both). ✓
- The inference does not. In the pre-patch code the store was `if (lane == r_local) { … scale_reg =
  scale_old; }` INSIDE `for (int r_local = 0; r_local < WT; ++r_local)` with `row = wave*WT + r_local`;
  the read is `if (in_pair && lane < WT) { int row = wave*WT + lane; float s = scale_reg[lane]; }`.
  So lane L's scalar already held the `scale_old` that lane L computed at the `r_local == L`
  iteration — the scale of exactly the row that the rescale multiplies for that lane. The patch
  writes `scale_reg[r_local] = __shfl_sync(mask, scale_old, r_local)`, so lane L's slot L holds the
  same `scale_old` from lane L. One write site, one read site (grep: lines 382 and 422 only), same
  value at the read. The measured register delta is 101 → 117 = +16 = `WT` floats: the patch added
  storage, not a changed value.
- Consequence: the eight unchanged launched digests are what a value-level no-op must produce. The
  per-lane-ownership hypothesis is **untested**, not falsified, and its fix member is **unbuilt**.
  `terminal.md:1` / `code-read.md:3` `SCALE_OWNERSHIP_FALSIFIED`, `GATE-CHANGELOG.md:478`
  "falsifying scale ownership", fleet 1058 "Scale ownership falsified" all carry the label forward.

### A2 — "three memory/ownership repairs land on identical numbers, so the class is dead and it points at numeric form" — WEAK (argument from absence)

Sources read: `r138-rescale/sweep/flag1/d128.json` (469e1fa5…), `r138-rescale/arithmetic.txt`,
`r142-window/compare-r138.json` (11/11 `same_as_r138`), `r144-window/compare-r142.json` (11/11),
`r139-reread/row-profile/d128.json`, `r142-window/occupancy.txt`.

- Every number re-derives: 444,839 differing entries = my band sum over 31 bands ✓; 227
  `entries_above_1e-3` = band sum ✓; `rows_below_32` all zero ✓; 944 differing rows of 978;
  3,004,416 total = 24×978×128 ✓, so the residual is 14.81% of entries, 227 of them above 1e-3.
- But there are two real repairs and one no-op (A1). R142-vs-R138 is a genuine value-path change
  (batch 1→4, rounds 8→2, smem 13,056→18,944 per `arithmetic.txt` vs `occupancy.txt`) landing on
  identical output — that is a real built negative for the staging batch/round count. R144 is not.
  "Three repairs, therefore the class" counts a no-op as a test.
- Output identity across changed variables excludes those variables and nothing wider. Still live
  inside the same "memory/ownership" neighbourhood and untested at the tips: the `S_PAD` row stride,
  the padded-row convention at the rescale site (`row` computed and never used — line 421, also
  flagged by cope-1221a), the neighbour-workgroup LDS aliasing question (still no granule artifact),
  and the P→bf16 rounding named as the next site. "The pattern is the finding" cannot carry weight
  here because a no-op produces the same pattern; that is the definition of an argument from absence.

### A3 — "the LDS overrun WAS the gross-error cause, proven by two independent repairs" — CONCLUSION SUPPORTED, PROOF CLAIM OVERSTATED, MECHANISM STILL UNLOCATED

Sources read: `r135-pv/sweep/flag1/d128.json` and `r124/r129/r131` flag1 d128 (all `f31690f85035…`),
`r138/r142/r144` (all `469e1fa5…`), `r138-rescale/arithmetic.txt`, `r144-window/sweep/compare.log`,
`epref-a1/epref_phi4-mini.log:2`, `flash_attention_wmma.hip` (one sizing call, print-only occupancy).

- Byte-identity across rounds re-derives: `f31690f85035` at R124/R129/R131/R135 → `469e1fa5` at
  R138/R142/R144, and the gross magnitude is gone: R124-era d128 `max_abs` 0.4255 (1221a's table)
  vs R144 rows978 `max_abs` 0.00390625 and rows978 252 entries above 1e-3 (`compare.log`). ✓
- The published proof form is the weak one; the banked form is stronger and cloudy did not state it.
  The two repairs are both "make the staging writes fit the allocated window", so they are the same
  hypothesis twice — but they differ in every other parameter (R138: batch 1, rounds 8, smem 13,056,
  blocks/CU 5; R142: batch 4, rounds 2, smem 18,944, blocks/CU 3). Batch, rounds, smem size and
  occupancy are dissociated while the fit is shared, and the gross symptom disappears in both. That
  is a real double-dissociation, and it is the argument the assertion should have used.
- "Proven" still fails on the mechanism half: nothing in the bank shows WHERE an out-of-window write
  landed. `lds=64KB` is banked (device line, `epref_phi4-mini.log:2`, and again in
  `r138`/`r142-window/sweep/flag1.log:2`) and the 5,888 B overrun is computed in `arithmetic.txt`,
  but no artifact prints the LDS granule or the per-workgroup LDS base — the 1221a CANNOT TELL
  (if the driver rounds each workgroup's LDS to a granule, the tail is dead padding and harmless).
  The only "bad batch=4" demonstration is a compile-time `static_assert` (`arithmetic.txt` GUARD
  RESULT, line 404) — a fit check, not a runtime reverse test that re-produces the gross error.
- Also unruled and now load-bearing: a neighbour-clobber mechanism predicts run-to-run
  nondeterminism, while the flag1 outputs are byte-stable across four wheels (f31690f8) and three
  more (469e1fa5). The bank has no repeated-run digest check on the re-tile arm to answer it.

### A4 — "growing the window buys parallelism: 3 blocks/CU at 18,944 B vs 2 for shipped at 32,768 B" — PAIRING SUPPORTED, DIRECTION REFUTED, IRRELEVANT TO THE WALL VERDICT

Sources read: `r142-window/occupancy.txt`, `r144-window/occupancy.txt`, `r142-window/sweep/flag0.log`
+ `flag1.log`, `r144-window/sweep/flag0.log` + `flag1.log`, `r138-rescale/sweep/flag1.log`,
`r135-pv/sweep/flag1.log`, `r124-fullwidth-layout/sweep/flag1.log`, `r139-reread/walls/analysis/summary.json`,
`r141/partition/analysis.json`.

- The pairing is in the primaries, not just inferable: `r142`/`r144` `sweep/flag0.log` carry
  `blocks_per_CU=2 … dynamic_smem=32768` and `blocks_per_CU=4 … dynamic_smem=16384`; `flag1.log`
  carries `blocks_per_CU=3 … dynamic_smem=18944` and `blocks_per_CU=6 … dynamic_smem=9472` — arm and
  smem on the same line. The dedup'd `occupancy.txt` drops the arm tag (smem only) and names D via
  the `[rescale-batch]` lines; joining on smem is sound (9472 ↔ `retile_value=1`).
  Registers must NOT be used for attribution: the same smem prints 164 (R142) then 216 (R144) at
  32768, and 101 → 117 at 18944; blocks/CU is stable, registers are not.
- Direction is refuted by example. The re-tile arm's own occupancy before the growth is banked:
  `[wmma-layout] blocks_per_CU=5` in `r124-fullwidth-layout/sweep/flag1.log`,
  `r135-pv/sweep/flag1.log` and `r138-rescale/sweep/flag1.log` (with `dynamic_smem=13056`/`8704`
  lines in the same logs and `smem_bytes=13056` in `arithmetic.txt`). The window growth took the
  re-tile from 5 to 3 blocks/CU — a launch-capacity loss — and 3 > 2 is a comparison to the shipped
  path only. Fleet 1057's "my struck 5->3 bar is dead" is the wrong reading: the 5→3 drop happened
  exactly as fleet 1046 predicted; the comparator was switched, not the measurement.
- Cost side, banked and pointing the other way: R139 paired walls on this wheel family
  (candidate 153.8537 / 154.9623 ms vs control 151.3887 / 145.6501 ms, delta −2.4650 / −9.3123 ms,
  `bar_met_both=false`, `lever_dies_outright=true`) and R141's partition puts the attention class at
  43.3414 ms candidate vs 35.1785 ms control (+8.1629 ms; that artifact's own label is
  `CONTAMINATED_FOR_CLASS_PRICING`). blocks/CU is a capacity metric across two different tile shapes
  (BM 64 vs 32, different grids), so it cannot price work per block, and on this lever the arm with
  more blocks/CU is the slower arm.
- Does it matter to the wall verdict? No — and that is the finding: R142 and R144 ran no walls at
  all (`session-summary.json`: `wall_sessions: NOT_RUN`), so the occupancy sentence moved no wall
  verdict. What it moved was a lever decision (fleet 1046 "do NOT grow dynamic smem" reversed in
  fleet 1057) — a lever unparked on a launch-side metric while the banked wall data says slower.
### A5 — "R145 branch (a): reproduce flag1 bitwise ⇒ the leftover is accumulation order ⇒ no re-tile can be bit-equal unless it reproduces shipped order ⇒ the family closes" — IMPOSSIBILITY LEG UNSUPPORTED, CLOSURE LEG CONTRADICTS HIS OWN RULE

Sources read: `flash_attention_wmma.hip:577-593` (route) and `:766/:778` (two instantiations),
`r144-window/sweep/analysis.json` (case list), `r144-window/code-read.md`, `r139-reread/session.env`
(`build=false`), `r140-partition/llama32/session.env`, `r141/partition/session.env`, fleet 1053.

- One emulation is a sufficiency datum, not a uniqueness proof. Reproducing flag1 bitwise shows the
  emulated order CAN produce this residual; it does not exclude other orders that also produce it,
  and a CPU order is not the hardware's fragment order, so it cannot bind what a re-tile must
  reproduce. "No re-tile can be bit-equal unless it reproduces shipped order" needs either a proof
  over the order space or a built sweep — one emulation is neither.
- A CPU emulation is not a BUILT negative under the rule he banked (fleet 1053: "closure needs a
  built negative per member"). The record's own vocabulary separates the two: the non-build sessions
  print `build=false` (`r139-reread/session.env`, `r140-partition/llama32/session.env`,
  `r141/partition/session.env`), and every closed round in this family carries a `build.env` with a
  wheel md5. So branch (a) landing as an emulation cannot close the family; the family may not close
  at the tips I read.
- Named members of the re-tile family that are still unbuilt at `5212696`/`15c5ee0`:
  1. **D=256 re-tile.** The route admits it (`return (D == 64 || D == 128 || D == 256);`,
     `flash_attention_wmma.hip:591`) and it is its own instantiation (`:778`), but the sweep is
     d32/d64/d96/d128 + rows32/64/128/512/978 + heads_single/grouped (`r144-window/sweep/analysis.json`):
     there is no d256 case, so a route-admitted, launched member has never been run under flag1.
  2. **The float32-P staging build** — R144's own next named site: `code-read.md` says the prediction
     is banked and "No prediction build was started".
  3. **A real scale-ownership value change** — R144 was a value-level no-op (A1), so that member is
     unbuilt, not falsified.
  4. **A re-tile that reproduces the shipped key-block order on the GPU** — exactly what branch (a)
     emulates and does not build.
- Note on what is banked for R145 at all: nothing. `grep -r "R145" evidence/p13-1218` = no hits, and
  `GATE-CHANGELOG.md` ends at the R144 row (line 478). The R145 branch text lives in fleet messages.

### A6 — machine-time ledger (246 + 144 + 26 + 20 + 188 + 183 = 807 s; "9 builds provable from build.env") — ONE FIGURE WRONG, TOTAL 5 S HIGH, DEAD ATTEMPTS UNCOUNTED

Sources read (stamps only): `r138-rescale/{build.env,session.env}`, `r139-reread/session.env`,
`r140-partition/llama32/session.env`, `r141/partition/session.env` + `attempts/attempt{1,2}/session.env`
+ `partition/finalization.env`, `r142-window/{build/build.env,sweep/session.env,session-summary.json}`,
`r144-window/{build/build.env,sweep/session.env,sweep/session.log,session-summary.json}`,
`git ls-tree -r HEAD | grep build.env`.

| round | claimed | banked stamp | ok |
|---|---|---|---|
| R138 | 246 s | `r138-rescale/session.env elapsed_s=246` (build 181 s from 00:41:56Z) | ✓ |
| R139 | 144 s | `r139-reread/session.env elapsed_s=144` (rc=1; includes the rc=127 attempt) | ✓ |
| R140 partition | 20 s | `r140-partition/llama32/session.env elapsed_s=20`, rc=2/failed=1 | ✓ counted, died-flagged |
| R141 partition | 26 s | `r141/partition/session.env elapsed_s=26`, rc=1 (`finalization.env`: first launcher stopped on an analyzer exception) | ✓ |
| R142 | 188 s | `r142-window/session-summary.json total_measured_elapsed_s=183` (build 181 + sweep 2) | ✗ 5 s high |
| R144 | 183 s | `r144-window/session-summary.json total_measured_elapsed_s=183` (build 180 + sweep 3) | ✓ |

- Correct sum of the same six sessions = **802 s**, not 807 s. The 5 s is the R142 figure.
- Machine time that is stamped and NOT in the ledger: `r141/attempts/attempt1` 24 s (rc=2) and
  `attempt2` 23 s (rc=2) = 47 s → stamped machine time inside the window is **849 s**.
- Attempts that died with no stamp of their own (inside a session stamp): R144's first flag0 arm
  (`sweep/session.log`: `INVARIANT-FIRST … 01:46:59 elapsed_s=1 rc=1` then a retry at 01:47:09;
  `terminal.md` names the LLVM disk-quota I/O failure and the `TMPDIR=/var/tmp` retry) and R139's
  first wall wrapper (`session.env wall_attempt1_rc=127 reason=missing_run_script`).
- Zero-stamp round: **R143** — `15c5ee0` commits `evidence/p13-1218/r143-reference/scripts/` (4
  drivers) and nothing else: no `build.env`, no `session.env`, no analysis. It contributes 0 s and no
  run, which is also the split the "R143 has not landed" exclusion needs (committed yes, run no).
- "9 builds tonight provable from build.env": `build.env` under `evidence/` = **15 records in 12
  round dirs**, all `build_rc=0`, earliest `2026-12-20T22:22:46Z` (`r116-retile`, elapsed 3 s). From
  R129 (23:31:58Z) on there are 9 ROUND DIRS with a build record but **10** build.env files
  (`r136-operand` has 181 s and 27 s records). Inside the ledger's own "since 00:41:56Z" window there
  are **3**. So 9 is a directory count under an unnamed window, not a build count from `build.env`.

### A7 — graded phi4 figure (145.6501–155.2205 ms = 65.6–69.9%, 24–28 ms short of 80%) — PERCENTAGES EXACT, SHORTFALL RANGE MIXES BASES, ONE BASIS MISSING

Sources read: `harness/pins/llama-anchors-9070xt-1209.json` (Phi-4-mini row: `prompt_n 978`,
`prefill_tok_s 9609.1`, `prefill_ms 101.778`), `r139-reread/walls/analysis/summary.json`,
`r141/digest-ledger.md:10`, `GATE-CHANGELOG.md` lines 9/12/15/476,
`evidence/p13-1218/r47-cope/graded/analysis.json:35` (`ms_per_step 13.759`).

- Anchor recomputed independently: 978 / 9609.1 = 101.7785 ms, matching the pinned
  `prefill_ms 101.778` ✓ (denominator named: the frozen llama.cpp single-pass prompt-eval time).
- Endpoints: 101.778 / 155.2205 = **65.570%** → 65.6 ✓; 101.778 / 145.6501 = **69.878%** → 69.9 ✓.
  The two endpoints pair with the right bases (`r141/digest-ledger.md:10` names them).
- 80% line: 101.778 / 0.8 = **127.2225 ms**. Shortfall of the published endpoints = **18.43 ms**
  (from 145.6501) and **28.00 ms** (from 155.2205). The published "24-28 ms" takes 24 from a
  different base — the shipping-wheel reference 151.13775 (23.915 ms) or the s1 control 151.3887
  (24.166 ms). Neither is an endpoint of the range being priced. A range stated as "24-28 ms short"
  over a wall range of "145.65-155.22" is a mixed-base figure.
- The bases are weaker than the framing implies: 145.6501 ms is the R139 **s2 same-wheel control**
  median (the flag-off arm), and that arm's own baseline block prints
  `within_accepted_set=false`, `within_scatter=false`, `baseline_gate_pass=false`
  (`walls/analysis/summary.json`); 155.2205 ms is `reference_median_ms` (the lineage accepted
  baseline, an older wheel). The lever's own medians are 153.8537 and 154.9623 ms = **66.15%** and
  **65.68%** — inside the range, never at its fast end. So the figure prices the shipped-path spread,
  while reading as if it priced the candidate.
- The standing basis rule is not satisfied: `GATE-CHANGELOG.md:12` (the 12-18 P0 conditions) rules
  the corrected wall = measured wall − the face's banked `ms_per_step`, applied identically to all
  seven faces, with "BOTH NUMBERS VISIBLE … the corrected board is what goes to the operator". With
  phi4's banked `ms_per_step` 13.772 (P2, quoted at `GATE-CHANGELOG.md:15`) / 13.759
  (`r47-cope/graded/analysis.json:35`), the corrected wall is 131.878–141.449 ms = **71.95%–77.18%**,
  and the shortfall to the 80% line is **4.66–14.23 ms** (131.878 − 127.2225 and 141.449 −
  127.2225). Only the uncorrected column appears in the
  R139/R141 record (`GATE-CHANGELOG.md:476`).

---

## WHAT THE BRIEF DID NOT LIST

1. **The class ceiling is not one banked number and it is the wrong side for this lever.** The
   framing "attention class 33-35 ms of a 145-155 ms wall" matches no single artifact: 33.947321
   ms/pass is the phi4 **control-only** attention kernel row in `r141/partition/analysis.json`,
   33.979589 ms/pass is llama32-3b's **candidate** attention class over a 131.675170 ms wall
   (`r140-partition/llama32/terminal.md`, coverage 0.8413/0.8328 → `COVERAGE_OUT_OF_BAND`),
   34.350711 ms is labelled "profiler kernel-ms, not a banked wall partition"
   (`r141/digest-ledger.md:11`), and 43.3414 ms is the phi4 candidate-arm attention sum. On the same
   phi4 run the re-tile's attention kernel is 42.101796 ms/pass vs the shipped 33.947321 — the lever
   starts 8.154 ms in the hole on its own class before it can win anything toward the gate.
2. **"Cannot reach the operator gate on its own" is base-dependent, not established.** With the
   24.9507 ms attention win (reconstructible only from fleet 1052: 34.350711 − 9.40 = 24.950711; it
   is computed nowhere in a banked file): 145.6501 − 24.9507 = 120.699 ms = **84.3%** (clears);
   151.13775 → 126.187 ms = **80.66%** (clears); 155.2205 → 130.270 ms = **78.13%** (misses by
   3.05 ms). Only the slowest base supports the claim; on the corrected (P0) basis every base clears
   it. So the "burning rounds on a capped face" judgement is not carried by these numbers — while the
   cost side of the same numbers (A4: +8.15 ms in class, −2.47/−9.31 ms on the wall) does say the
   rounds are not buying a win either.
3. **"Shipped path unaffected" is true but partly by join, not by a printed check.** R138 and R144
   print it (`r138-rescale/invariant/d128.json byte_identical_to_r124=true`,
   `r144-window/sweep/invariant/d128.json`, both summaries `shipped_invariant_pass=true`) ✓. R142 did
   NOT run the R124 invariant (`r142-window/terminal.md` LATER_GATES). Its shipped-path identity is
   recoverable only transitively: `compare-r138.json`'s `r142_flag0` equals `compare-r142.json`'s
   `r144_flag0` on 11/11 cases (I diffed them), and `r144_flag0` is the R124 bank. No artifact states
   that check.
4. **File-count labels name the wrong set.** `FILE-COUNT.txt` reads "Tracked files at tip: 67/67/80/95"
   while the tip tracks **6,935** files; the numbers equal the file counts under each round directory
   (verified: 67/67/80/95 by both `find` and `git ls-tree`). The R140/R141 arithmetic (7+37+88 = 132,
   +1 changelog = 133) checks out against fleet 1055's correction ✓.
5. **Gate authority.** The record is honest about the ≥6 ms bar ("a Cloudy lane screening threshold,
   not an operator gate", `GATE-CHANGELOG.md:476`) and about the pools ("profiler kernel-ms with only
   67.29% wall coverage") ✓. But the R139/R142/R144 rows' authority column names Cloudy only
   ("Cloudy R142 order", "Cloudy R144 order and change review"), and the strict bitwise-equal-on-11
   gate is Cloudy's own (fleet 983, re-stated after fleet 986/988 struck the R123 bitwise and
   occupancy claims). The only operator-verbatim gate in the file is "min 80% pp across all models"
   (`GATE-CHANGELOG.md:9`). The practical effect: three of the last four rounds ended on a
   2-3-second self-set gate before the operator's own bar (the wall) was touched — walls were NOT
   RUN at R138, R142, R144 and were last run at R139.
6. **Contamination rule is applied without its arithmetic.** `r141/partition/analysis.json` publishes
   `CONTAMINATED_FOR_CLASS_PRICING` with `threshold_movement_ratio 0.03` and 6 contaminated rows of 44
   (all of them non-attention copy/subtract kernels at 4.98-16.11% movement), yet the attention rows
   are individually `contaminated=false`. The record quotes neither the per-row movement that tripped
   the label nor which class share survives it — so "no reference-side class share may be quoted" is
   right, and the phi4 attention shares quoted in item 1 above are inside the same flagged run.

---

## COPES FOUND

1. **The label that clears a failure (class 5)** — `SCALE_OWNERSHIP_FALSIFIED`
   (`r144-window/terminal.md:1`, `code-read.md:3`, `GATE-CHANGELOG.md:478`, fleet 1057/1058). The
   site it names was never exercised at the value level: `scale_reg` is written at line 382
   (`scale_reg[r_local] = __shfl_sync(mask, scale_old, r_local)`) and read at line 422
   (`float s = scale_reg[lane]`), which is the same value the pre-patch scalar held in that lane.
2. **The self-graded pass (class 9)** — identical digests read as a built negative without a
   value-level null-prover. This is the identical move cope-1221a broke on R129/R131/R135
   ("provable no-ops"); the campaign built a fourth one and graded it as a falsification.
3. **The wrong denominator / mixed base (class 3)** — "24-28 ms short" for a range whose endpoints
   give 18.43 and 28.00 ms (`r139-reread/walls/analysis/summary.json` + the pinned 101.778 ms
   anchor); the 24 comes from 151.13775/151.3887, which are not endpoints of the published range.
4. **The comparator switch (a stale-number variant, class 2 inverted)** — fleet 1057 "my struck 5->3
   bar is dead": the 5→3 drop is banked (`blocks_per_CU=5` in `r124`/`r135`/`r138` `sweep/flag1.log`)
   and happened as fleet 1046 predicted; the number was not corrected, the baseline was swapped to
   the shipped path's 2.
5. **The mechanism story told as a measurement (class 4)** — "proven by two independent repairs
   producing byte-identical outputs". Output identity is not a placement measurement; no artifact in
   the bank shows where an out-of-window write lands (no LDS granule, no per-workgroup base).
6. **The argument from absence** — "the memory/ownership class is dead", from three variables of
   which one is a no-op and none is the class.
7. **The unsourced status (class 10)** — "807 s" and "9 builds tonight provable from build.env":
   the stamps give 802 s for those six sessions (849 s with the dead R141 attempts), and `build.env`
   gives 15 records tonight / 10 in the 23:31:58Z→01:43:32Z window / 3 inside the ledger's own window.
8. **Not found (cleared): the invented gate (class 7).** The ≥6 ms bar and the profiler pools are
   explicitly labelled non-operator in the record, and the frozen anchor values, the decode leg, the
   80% prefill gate and the R143 non-landing are all consistent with what the brief stakes.

## REFUTED BY EXAMPLE

- **A1** — source `89b39a4:mlx/backend/rocm/flash_attention_wmma.hip` lines 327-382 (the
  `for (r_local = 0; r_local < WT; ++r_local)` loop with `row = wave*WT + r_local` and the
  `if (lane == r_local)` store) against line 422 (`float s = scale_reg[lane]` under
  `int row = wave*WT + lane`): the pre-patch per-lane scalar already owned its own row's scale, so
  the patch changed storage shape only (registers 101 → 117 = +`WT` floats).
- **A4** — `[wmma-layout] blocks_per_CU=5` banked in `r124-fullwidth-layout/sweep/flag1.log`,
  `r135-pv/sweep/flag1.log`, `r138-rescale/sweep/flag1.log` (re-tile at `dynamic_smem=13056`;
  65,536/13,056 = 5.02 and 65,536/8,704 = 7.53 reproduce the printed 5 and 7): the window growth
  took the re-tile from 5 to 3 blocks/CU, so growth costs launch capacity.
- **A4 direction, cost side** — `r139-reread/walls/analysis/summary.json`
  (`delta_ms=-2.4650278501212597`, `-9.31226322427392`, `bar_met_both=false`,
  `lever_dies_outright=true`) and `r141/partition/analysis.json` (attention 43.3414 candidate vs
  35.1785 control) both put the re-tile arm slower than the shipped arm.
- **A5 closure** — `flash_attention_wmma.hip:591` admits D=256 and `:778` instantiates it, while
  `r144-window/sweep/analysis.json` has no d256 case: a route-admitted member of the family is
  unbuilt, so the family cannot close on branch (a).
- **A3 proof form, in cloudy's favour** — `r138-rescale/arithmetic.txt` (batch 1, 2,560 B inside
  4,352 B, smem 13,056) against `r142-window/occupancy.txt` (`retile=1 D=128 … chosen_batch=4
  smem_bytes=18944`): the two repairs differ in batch, rounds, smem and measured occupancy and agree
  only in "the write fits" — the dissociation that actually supports the conclusion, and it is not
  the argument the assertion states.
- **The shipped-path worry** — `r144-window/sweep/invariant/d128.json` (`byte_identical_to_r124=true`)
  plus 11/11 flag0 agreement between `compare-r138.json` and `compare-r142.json`: nothing moved on
  the flag-off path at any tip that printed it.

## THE GAP (asserted with nothing in a file)

1. **Write placement.** No artifact prints the LDS granule, the per-workgroup LDS base, or a
   corruption address. "The overrun corrupted the neighbour" is arithmetic plus inference, and the
   driver-rounds-the-granule alternative (writes land in dead padding) is still unruled.
2. **Determinism under the overrun.** The mechanism implies an asynchronous neighbour clobber, which
   predicts run-to-run variation; the bank has byte-stable flag1 digests across seven wheels but no
   repeated-run digest check on the re-tile arm. Unanswered from 1221a, and it now bears on whether
   the two "fit" repairs removed the overrun or something that changed with it.
3. **Value-level null-provers.** For R142 (a real config change) and R144 (a no-op) the bank carries
   launch-config prints and register counts, not the values that reached the rescale multiply.
   Without it, "identical output" cannot be told apart from "identical input to the output".
4. **The corrected-wall column** required by the 12-18 P0 conditions (`GATE-CHANGELOG.md:12`) — the
   phi4 figure is published on one basis only.
5. **Which movement tripped `CONTAMINATED_FOR_CLASS_PRICING` and which class shares survive it** —
   the artifact flags 6 rows and leaves the attention rows `contaminated=false`; the record quotes
   the label, not the rule's arithmetic.
6. **R145 as an object.** No `evidence/p13-1218/r145*` directory, no `build.env`, no
   `GATE-CHANGELOG.md` row: the branch-(a)/(b) plan exists only in fleet messages, so its closure
   consequence is currently unbanked by construction.
7. **The reverse test for the overrun.** Nothing re-introduces an out-of-window write at runtime and
   shows the gross error return; the only demonstration is a compile-time `static_assert`.

## CHEAPEST NEXT TEST

One read, zero card seconds, then one build.

1. **Read-only (settles the biggest item now):** quote `flash_attention_wmma.hip` 327-382 and 422 in
   a correction line and restate the R144 verdict from FALSIFIED to **UNTESTED (value-level no-op)**,
   in `GATE-CHANGELOG.md:478`, fleet 1057/1058, and the R144 `terminal.md` — the same words cloudy
   used for his own 2,560 B slip (fleet 1047). Expected result: the ledger of built negatives drops
   from three to two and the scale-ownership member returns to the unbuilt list.
2. **One build (~180 s + 3 s, `r144-window/scripts/` already scripts it):** the pre-registered
   float32-P staging arm from `r144-window/code-read.md`, plus a value-level null-prover line that
   prints per wave/lane the `scale_reg[lane]` value and the last-iteration `scale_old` at the rescale
   site — and one added **d256** sweep case so the last route-admitted member is priced. Expected:
   (a) the 8 launched cases flip to bitwise-equal to flag0 → the leftover is P rounding, and the
   family narrows honestly; (b) digests stay `469e1fa5…` AND the null-prover shows values that
   changed → P rounding is falsified for the first time with real evidence; (c) digests stay
   `469e1fa5…` and the null-prover shows the same values the pre-patch build would have read → the
   arm is a fifth no-op and must be reported VOID, not negative. If d256 launches and is bit-equal,
   the family narrows to D=64/128 and the closure claim becomes testable member-by-member.

Do not spend another round on window/ownership parameters until the null-prover is in the build: the
last four rounds produced 3 identical digest sets and the only way to tell a negative from a no-op is
to print the value that was changed.

---

## SELF-CORRECTION IN THIS CARD

The corrected-basis shortfall first went out as "4.66-9.66 ms"; recomputed from the absolutes it is
**4.66-14.23 ms** (131.8781 ms and 141.4485 ms against the 127.2225 ms 80% line, anchor 101.778 ms).
The direction is unchanged - on the corrected basis the attention win of 24.9507 ms clears the line
from every base (95.2% and 87.4%) - but the figure quoted here was dictated before it was recomputed,
which is the same slip fleet 1047 owns for the 2,560 B line.
